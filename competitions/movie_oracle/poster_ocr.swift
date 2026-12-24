// Input lines are Id<TAB>base64(JPEG). The Python driver writes the result in input order.
import Foundation
import Vision

while let line = readLine() {
    try autoreleasepool {
        let fields = line.split(separator: "\t", maxSplits: 1)
        let data = Data(base64Encoded: String(fields[1]))!
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        request.recognitionLanguages = ["en-US", "ru-RU"]
        request.minimumTextHeight = 0.024
        try VNImageRequestHandler(data: data, options: [:]).perform([request])
        let lines = (request.results ?? []).compactMap { observation -> String? in
            guard let item = observation.topCandidates(1).first, item.confidence >= 0.28 else { return nil }
            return item.string.replacingOccurrences(of: "\t", with: " ").replacingOccurrences(of: "\n", with: " ")
        }
        print("\(fields[0])\t\(lines.joined(separator: " | "))")
        fflush(stdout)
    }
}
