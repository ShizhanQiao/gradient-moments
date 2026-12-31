#import <Foundation/Foundation.h>
#import <Vision/Vision.h>
#import <ImageIO/ImageIO.h>

static NSArray<NSString *> *detectStrictPrivacyFlags(NSString *fullText, NSInteger lineCount) {
    if (fullText.length == 0) return @[];
    NSMutableSet<NSString *> *flags = [NSMutableSet set];
    NSRange allRange = NSMakeRange(0, fullText.length);

    static NSRegularExpression *reID = nil;
    static NSRegularExpression *rePhone = nil;
    static NSRegularExpression *reBank = nil;
    static NSRegularExpression *reEmail = nil;
    static NSRegularExpression *reCode = nil;
    static NSRegularExpression *rePlate = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        reID = [NSRegularExpression regularExpressionWithPattern:@"(?<![0-9])[1-9][0-9]{5}(19|20)[0-9]{2}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx](?![0-9])" options:0 error:nil];
        rePhone = [NSRegularExpression regularExpressionWithPattern:@"(?<![0-9])1[3-9][0-9]{9}(?![0-9])" options:0 error:nil];
        reBank = [NSRegularExpression regularExpressionWithPattern:@"(?<![0-9])(62|4[0-9]|5[1-5])[0-9]{14,17}(?![0-9])" options:0 error:nil];
        reEmail = [NSRegularExpression regularExpressionWithPattern:@"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}" options:0 error:nil];
        reCode = [NSRegularExpression regularExpressionWithPattern:@"(验证码|动态码|校验码|取件码|密码)[:：\\s]*[0-9A-Za-z]{4,8}" options:0 error:nil];
        rePlate = [NSRegularExpression regularExpressionWithPattern:@"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][·•\\-\\s]?[A-HJ-NP-Z0-9]{5,6}" options:0 error:nil];
    });

    if ([reID firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"id_card"];
    if ([rePhone firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"phone"];
    if ([reBank firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"bank_card"];
    if ([reEmail firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"email"];
    if ([reCode firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"verification_code"];
    if ([rePlate firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"license_plate"];

    NSArray<NSString *> *kwPrivacy = @[
        @"身份证", @"公民身份", @"银行卡", @"收款码", @"向商家付款", @"发票", @"纳税人识别号",
        @"订单编号", @"运单号", @"快递单号", @"电子回单", @"交易单号", @"登机牌", @"身份证号", @"微信号", @"扫一扫",
        @"试穿请保留", @"拆除不退不换"
    ];
    for (NSString *kw in kwPrivacy) {
        if ([fullText containsString:kw]) {
            [flags addObject:[NSString stringWithFormat:@"kw:%@", kw]];
        }
    }
    return [[flags allObjects] sortedArrayUsingSelector:@selector(compare:)];
}

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        if (argc < 3) {
            fprintf(stderr, "Usage: %s <input_files.json> <output.json>\n", argv[0]);
            return 1;
        }
        NSString *inPath = [NSString stringWithUTF8String:argv[1]];
        NSString *outPath = [NSString stringWithUTF8String:argv[2]];
        NSData *data = [NSData dataWithContentsOfFile:inPath];
        NSArray<NSDictionary *> *items = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![items isKindOfClass:[NSArray class]]) return 1;

        NSMutableArray *results = [NSMutableArray arrayWithCapacity:items.count];
        for (NSDictionary *item in items) {
            @autoreleasepool {
                NSNumber *pk = item[@"pk"];
                NSString *path = item[@"path"];
                NSURL *url = [NSURL fileURLWithPath:path];

                VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithURL:url options:@{}];
                VNDetectBarcodesRequest *barcodeReq = [[VNDetectBarcodesRequest alloc] init];
                VNRecognizeTextRequest *ocrReq = [[VNRecognizeTextRequest alloc] init];
                ocrReq.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
                ocrReq.recognitionLanguages = @[@"zh-Hans", @"en-US"];
                VNDetectFaceRectanglesRequest *faceReq = [[VNDetectFaceRectanglesRequest alloc] init];
                VNGenerateAttentionBasedSaliencyImageRequest *salReq = [[VNGenerateAttentionBasedSaliencyImageRequest alloc] init];

                NSError *err = nil;
                BOOL ok = [handler performRequests:@[barcodeReq, ocrReq, faceReq, salReq] error:&err];

                NSMutableString *allText = [NSMutableString string];
                NSInteger textLines = 0;
                double textArea = 0.0;
                for (VNRecognizedTextObservation *t in ocrReq.results) {
                    VNRecognizedText *top = [t topCandidates:1].firstObject;
                    if (!top || top.confidence < 0.4f) continue;
                    NSString *s = [top.string stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                    if (s.length == 0) continue;
                    textLines++;
                    textArea += t.boundingBox.size.width * t.boundingBox.size.height;
                    if (allText.length > 0) [allText appendString:@"\n"];
                    [allText appendString:s];
                }
                NSArray<NSString *> *pFlags = detectStrictPrivacyFlags(allText, textLines);

                // Compute smart focal center (normalized x in [0,1], y_top in [0,1] from top)
                double cx = 0.5, cy_top = 0.5;
                NSString *focusSource = @"center";
                if (faceReq.results.count > 0) {
                    double minX = 1.0, maxX = 0.0, minY = 1.0, maxY = 0.0;
                    for (VNFaceObservation *f in faceReq.results) {
                        CGRect b = f.boundingBox;
                        minX = MIN(minX, b.origin.x);
                        maxX = MAX(maxX, b.origin.x + b.size.width);
                        minY = MIN(minY, b.origin.y);
                        maxY = MAX(maxY, b.origin.y + b.size.height);
                    }
                    cx = (minX + maxX) * 0.5;
                    // Vision origin is bottom-left; bias slightly below face center to include shoulders
                    double cy_bl = (minY + maxY) * 0.5;
                    cy_top = MIN(1.0, MAX(0.0, 1.0 - cy_bl + 0.05));
                    focusSource = @"face";
                } else if (salReq.results.firstObject.salientObjects.count > 0) {
                    double sumW = 0, sumX = 0, sumY = 0;
                    for (VNRectangleObservation *o in salReq.results.firstObject.salientObjects) {
                        CGRect b = o.boundingBox;
                        double w = MAX(b.size.width * b.size.height, 0.001);
                        sumX += (b.origin.x + b.size.width * 0.5) * w;
                        sumY += (b.origin.y + b.size.height * 0.5) * w;
                        sumW += w;
                    }
                    if (sumW > 0) {
                        cx = sumX / sumW;
                        cy_top = 1.0 - (sumY / sumW);
                        focusSource = @"saliency";
                    }
                }

                [results addObject:@{
                    @"pk": pk,
                    @"ok": @(ok),
                    @"barcode_count": @(barcodeReq.results.count),
                    @"text_lines": @(textLines),
                    @"text_area": @(round(textArea * 10000.0) / 10000.0),
                    @"privacy_flags": pFlags,
                    @"face_count": @(faceReq.results.count),
                    @"crop_cx": @(round(cx * 10000.0) / 10000.0),
                    @"crop_cy_top": @(round(cy_top * 10000.0) / 10000.0),
                    @"focus_source": focusSource
                }];
            }
        }

        NSData *outData = [NSJSONSerialization dataWithJSONObject:results options:NSJSONWritingPrettyPrinted error:nil];
        [outData writeToFile:outPath atomically:YES];
        printf("[VisionQA] Analyzed %lu full-res photos -> %s\n", (unsigned long)results.count, outPath.UTF8String);
    }
    return 0;
}
