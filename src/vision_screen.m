#import <Foundation/Foundation.h>
#import <Vision/Vision.h>

static NSArray<NSString *> *detectPrivacyFlags(NSString *fullText, NSInteger lineCount) {
    if (fullText.length == 0) return @[];
    NSMutableSet<NSString *> *flags = [NSMutableSet set];
    NSRange allRange = NSMakeRange(0, fullText.length);

    static NSRegularExpression *reID = nil;
    static NSRegularExpression *rePhone = nil;
    static NSRegularExpression *reBank = nil;
    static NSRegularExpression *reEmail = nil;
    static NSRegularExpression *reChatTime = nil;
    static NSRegularExpression *reCode = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        reID = [NSRegularExpression regularExpressionWithPattern:@"(?<![0-9])[1-9][0-9]{5}(19|20)[0-9]{2}(0[1-9]|1[0-2])(0[1-9]|[12][0-9]|3[01])[0-9]{3}[0-9Xx](?![0-9])" options:0 error:nil];
        rePhone = [NSRegularExpression regularExpressionWithPattern:@"(?<![0-9])1[3-9][0-9]{9}(?![0-9])" options:0 error:nil];
        reBank = [NSRegularExpression regularExpressionWithPattern:@"(?<![0-9])(62|4[0-9]|5[1-5])[0-9]{14,17}(?![0-9])" options:0 error:nil];
        reEmail = [NSRegularExpression regularExpressionWithPattern:@"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}" options:0 error:nil];
        reChatTime = [NSRegularExpression regularExpressionWithPattern:@"(昨天|星期[一二三四五六日天]|上午|下午)\\s*[0-2]?[0-9]:[0-5][0-9]" options:0 error:nil];
        reCode = [NSRegularExpression regularExpressionWithPattern:@"(验证码|动态码|校验码|取件码|密码)[:：\\s]*[0-9A-Za-z]{4,8}" options:0 error:nil];
    });

    if ([reID firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"id_card"];
    if ([rePhone firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"phone"];
    if ([reBank firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"bank_card"];
    if ([reEmail firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"email"];
    if ([reChatTime firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"chat_timestamp"];
    if ([reCode firstMatchInString:fullText options:0 range:allRange]) [flags addObject:@"verification_code"];

    NSArray<NSString *> *kwPrivacy = @[
        @"身份证", @"公民身份", @"银行卡", @"卡号", @"收款码", @"向商家付款", @"微信支付", @"支付宝",
        @"发票", @"税号", @"纳税人识别号", @"订单编号", @"订单号", @"运单号", @"快递单号", @"收货人", @"收件人",
        @"电子回单", @"交易单号", @"账单详情", @"付款方式", @"支付成功", @"转账", @"余额",
        @"合同", @"甲方", @"乙方", @"保密", @"机密", @"报销", @"工资", @"薪资",
        @"登机牌", @"车票", @"身份证号", @"手机号", @"联系电话", @"微信号", @"扫一扫", @"长按识别"
    ];
    for (NSString *kw in kwPrivacy) {
        if ([fullText containsString:kw]) {
            [flags addObject:[NSString stringWithFormat:@"kw:%@", kw]];
        }
    }

    NSArray<NSString *> *kwWork = @[
        @"PPT", @"Excel", @"Word", @"PDF", @"Keynote", @"Notion", @"Feishu", @"Lark", @"GitHub",
        @"python", @"def ", @"import ", @"SELECT ", @"http://", @"https://", @"www.",
        @"会议纪要", @"周报", @"日报", @"OKR", @"KPI", @"需求文档", @"排期", @"待办", @"复盘", @"转化率", @"完播率"
    ];
    NSInteger workHits = 0;
    for (NSString *kw in kwWork) {
        if ([fullText rangeOfString:kw options:NSCaseInsensitiveSearch].location != NSNotFound) {
            workHits++;
        }
    }
    if (workHits >= 2 || (workHits >= 1 && lineCount >= 5)) {
        [flags addObject:@"work_text"];
    }

    return [[flags allObjects] sortedArrayUsingSelector:@selector(compare:)];
}

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        if (argc < 4) {
            fprintf(stderr, "Usage: %s <input_manifest.json> <output.jsonl> <output_fp.bin> [concurrency]\n", argv[0]);
            return 1;
        }
        NSString *inPath = [NSString stringWithUTF8String:argv[1]];
        NSString *outJsonlPath = [NSString stringWithUTF8String:argv[2]];
        NSString *outFpPath = [NSString stringWithUTF8String:argv[3]];
        int concurrency = (argc >= 5) ? atoi(argv[4]) : 4;
        if (concurrency < 1) concurrency = 1;
        if (concurrency > 8) concurrency = 8;

        NSData *inData = [NSData dataWithContentsOfFile:inPath];
        if (!inData) {
            fprintf(stderr, "Failed to read input manifest: %s\n", argv[1]);
            return 1;
        }
        NSError *jsonErr = nil;
        NSArray<NSDictionary *> *items = [NSJSONSerialization JSONObjectWithData:inData options:0 error:&jsonErr];
        if (![items isKindOfClass:[NSArray class]]) {
            fprintf(stderr, "Invalid JSON array: %s\n", jsonErr.localizedDescription.UTF8String);
            return 1;
        }

        NSUInteger total = items.count;
        printf("[Vision] Screening %lu images with concurrency=%d...\n", (unsigned long)total, concurrency);
        fflush(stdout);

        [[NSFileManager defaultManager] createFileAtPath:outJsonlPath contents:nil attributes:nil];
        NSFileHandle *jsonlHandle = [NSFileHandle fileHandleForWritingAtPath:outJsonlPath];
        [[NSFileManager defaultManager] createFileAtPath:outFpPath contents:nil attributes:nil];
        NSFileHandle *fpHandle = [NSFileHandle fileHandleForWritingAtPath:outFpPath];

        dispatch_queue_t workQueue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_queue_t writeQueue = dispatch_queue_create("vision.write.queue", DISPATCH_QUEUE_SERIAL);
        dispatch_semaphore_t sem = dispatch_semaphore_create(concurrency);
        dispatch_group_t group = dispatch_group_create();

        __block NSInteger doneCount = 0;
        __block NSInteger fpIndex = 0;
        __block NSUInteger fpDimSaved = 0;
        NSDate *t0 = [NSDate date];

        for (NSUInteger i = 0; i < total; i++) {
            NSDictionary *item = items[i];
            NSNumber *pk = item[@"pk"];
            NSString *thumbPath = item[@"thumb_path"];
            if (!thumbPath || thumbPath.length == 0) continue;

            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            dispatch_group_async(group, workQueue, ^{
                @autoreleasepool {
                    NSURL *url = [NSURL fileURLWithPath:thumbPath];
                    VNImageRequestHandler *handler = [[VNImageRequestHandler alloc] initWithURL:url options:@{}];

                    VNDetectBarcodesRequest *barcodeReq = [[VNDetectBarcodesRequest alloc] init];
                    VNCalculateImageAestheticsScoresRequest *aesReq = [[VNCalculateImageAestheticsScoresRequest alloc] init];
                    VNClassifyImageRequest *clsReq = [[VNClassifyImageRequest alloc] init];
                    VNRecognizeTextRequest *ocrReq = [[VNRecognizeTextRequest alloc] init];
                    ocrReq.recognitionLevel = VNRequestTextRecognitionLevelFast;
                    ocrReq.usesLanguageCorrection = NO;
                    ocrReq.recognitionLanguages = @[@"zh-Hans", @"en-US"];
                    VNGenerateImageFeaturePrintRequest *fpReq = [[VNGenerateImageFeaturePrintRequest alloc] init];

                    NSError *err = nil;
                    BOOL ok = [handler performRequests:@[barcodeReq, aesReq, clsReq, ocrReq, fpReq] error:&err];

                    NSMutableDictionary *res = [NSMutableDictionary dictionary];
                    res[@"pk"] = pk;
                    res[@"ok"] = @(ok);
                    if (!ok && err) {
                        res[@"error"] = err.localizedDescription;
                    }

                    // 1. Barcodes
                    NSMutableArray *barcodeTypes = [NSMutableArray array];
                    for (VNBarcodeObservation *b in barcodeReq.results) {
                        if (b.symbology) [barcodeTypes addObject:b.symbology];
                    }
                    res[@"barcode_count"] = @(barcodeTypes.count);
                    res[@"barcode_types"] = barcodeTypes;

                    // 2. Aesthetics & isUtility
                    VNImageAestheticsScoresObservation *aesObs = aesReq.results.firstObject;
                    if (aesObs) {
                        res[@"vision_is_utility"] = @(aesObs.isUtility);
                        res[@"vision_aesthetic"] = @(aesObs.overallScore);
                    } else {
                        res[@"vision_is_utility"] = @NO;
                        res[@"vision_aesthetic"] = @(0.0);
                    }

                    // 3. Classifications (top 18 with conf >= 0.08)
                    NSMutableArray *labels = [NSMutableArray array];
                    for (VNClassificationObservation *c in clsReq.results) {
                        if (c.confidence < 0.08f) break;
                        [labels addObject:@{@"id": c.identifier, @"c": @(round(c.confidence * 1000.0) / 1000.0)}];
                        if (labels.count >= 18) break;
                    }
                    res[@"labels"] = labels;

                    // 4. OCR metrics + privacy flags (do NOT store raw personal text)
                    NSMutableString *allText = [NSMutableString string];
                    double textArea = 0.0;
                    NSInteger textLines = 0;
                    NSInteger textChars = 0;
                    for (VNRecognizedTextObservation *t in ocrReq.results) {
                        VNRecognizedText *top = [t topCandidates:1].firstObject;
                        if (!top || top.confidence < 0.35f) continue;
                        NSString *s = [top.string stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
                        if (s.length == 0) continue;
                        textLines++;
                        textChars += s.length;
                        textArea += t.boundingBox.size.width * t.boundingBox.size.height;
                        if (allText.length > 0) [allText appendString:@"\n"];
                        [allText appendString:s];
                    }
                    NSArray<NSString *> *pFlags = detectPrivacyFlags(allText, textLines);
                    res[@"text_lines"] = @(textLines);
                    res[@"text_chars"] = @(textChars);
                    res[@"text_area"] = @(round(textArea * 10000.0) / 10000.0);
                    res[@"privacy_flags"] = pFlags;

                    // 5. FeaturePrint data (float32 vector)
                    VNFeaturePrintObservation *fpObs = fpReq.results.firstObject;
                    NSData *fpData = nil;
                    NSUInteger fpCount = 0;
                    if (fpObs && fpObs.elementType == VNElementTypeFloat && fpObs.data.length == fpObs.elementCount * sizeof(float)) {
                        fpData = fpObs.data;
                        fpCount = fpObs.elementCount;
                    }

                    dispatch_sync(writeQueue, ^{
                        if (fpData && fpCount > 0) {
                            if (fpDimSaved == 0) fpDimSaved = fpCount;
                            if (fpCount == fpDimSaved) {
                                res[@"fp_idx"] = @(fpIndex);
                                res[@"fp_dim"] = @(fpCount);
                                [fpHandle writeData:fpData];
                                fpIndex++;
                            }
                        }
                        NSData *lineData = [NSJSONSerialization dataWithJSONObject:res options:0 error:nil];
                        if (lineData) {
                            [jsonlHandle writeData:lineData];
                            [jsonlHandle writeData:[@"\n" dataUsingEncoding:NSUTF8StringEncoding]];
                        }
                        doneCount++;
                        if (doneCount % 250 == 0 || doneCount == (NSInteger)total) {
                            NSTimeInterval dt = [[NSDate date] timeIntervalSinceDate:t0];
                            printf("  [Vision] %ld/%lu (%.1fs, %.1f img/s)\n", (long)doneCount, (unsigned long)total, dt, doneCount / MAX(dt, 0.001));
                            fflush(stdout);
                        }
                    });
                }
                dispatch_semaphore_signal(sem);
            });
        }

        dispatch_group_wait(group, DISPATCH_TIME_FOREVER);
        [jsonlHandle closeFile];
        [fpHandle closeFile];
        NSTimeInterval totalDt = [[NSDate date] timeIntervalSinceDate:t0];
        printf("[Vision] Done %ld images in %.2fs (fp_count=%ld, fp_dim=%lu)\n", (long)doneCount, totalDt, (long)fpIndex, (unsigned long)fpDimSaved);
        fflush(stdout);
    }
    return 0;
}
