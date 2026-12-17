#include "FrameWorker.h"
#include <QThread>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/videoio.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <new>
#include <stdexcept>
#include <vector>
#include <thread>
#include <mutex>
#include <atomic>
#include <future>
#include <condition_variable>

namespace {
using Clock = std::chrono::steady_clock;

std::filesystem::path pathOf(const QString& path) {
#ifdef _WIN32
    return std::filesystem::path(path.toStdWString());
#else
    return std::filesystem::path(path.toStdString());
#endif
}

cv::Mat openImage(const QString& path) {
    std::ifstream stream(pathOf(path), std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("Không thể mở ảnh");
    const std::streamoff size = stream.tellg();
    if (size <= 0) throw std::runtime_error("Ảnh rỗng hoặc không xác định được kích thước");
    if (static_cast<std::uintmax_t>(size) >
        static_cast<std::uintmax_t>(std::numeric_limits<std::size_t>::max()) ||
        size > std::numeric_limits<std::streamsize>::max())
        throw std::runtime_error("Kích thước file ảnh vượt giới hạn bộ nhớ");
    std::vector<uchar> bytes(static_cast<std::size_t>(size));
    stream.seekg(0, std::ios::beg);
    if (!stream.read(reinterpret_cast<char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size())))
        throw std::runtime_error("Không đọc được toàn bộ dữ liệu ảnh");
    return cv::imdecode(bytes, cv::IMREAD_COLOR);
}

// Lọc nhiễu gói UDP ngắn hạn nhưng tự thích nghi tức thì khi camera vào hồng ngoại (IR) hoặc quay mảng xám lớn
bool isFrameCorrupted(const cv::Mat& bgr, double& emaChroma, double& emaSharpness, int& badStreak) {
    if (bgr.empty() || bgr.channels() < 3) return true;

    cv::Mat smallBgr, gray;
    cv::resize(bgr, smallBgr, cv::Size(160, 90), 0.0, 0.0, cv::INTER_NEAREST);
    cv::cvtColor(smallBgr, gray, cv::COLOR_BGR2GRAY);

    // Đo độ sắc nét biên cạnh (bao gồm cả dòng chữ OSD ngày giờ của camera)
    cv::Mat diffX, diffY;
    cv::absdiff(gray.colRange(1, gray.cols), gray.colRange(0, gray.cols - 1), diffX);
    cv::absdiff(gray.rowRange(1, gray.rows), gray.rowRange(0, gray.rows - 1), diffY);
    const double sharpness = 0.5 * (cv::mean(diffX)[0] + cv::mean(diffY)[0]);

    // Đo độ đậm màu trung bình
    const int totalPixels = smallBgr.rows * smallBgr.cols;
    double sumChroma = 0.0;
    for (int y = 0; y < smallBgr.rows; ++y) {
        const cv::Vec3b* row = smallBgr.ptr<cv::Vec3b>(y);
        for (int x = 0; x < smallBgr.cols; ++x) {
            const int maxC = std::max({row[x][0], row[x][1], row[x][2]});
            const int minC = std::min({row[x][0], row[x][1], row[x][2]});
            sumChroma += static_cast<double>(maxC - minC);
        }
    }
    const double chroma = sumChroma / static_cast<double>(totalPixels);

    // Khởi tạo mốc ngay từ khung hình đầu tiên
    if (emaChroma < 0.0 || emaSharpness < 0.0) {
        emaChroma = chroma;
        emaSharpness = sharpness;
        badStreak = 0;
        return false;
    }

    // Chỉ coi là lỗi nếu khung bị bệt phẳng hoàn toàn (mất cả chi tiết biên) hoặc tụt màu đột ngột trong tích tắc
    const bool completelyFlat = (sharpness < 1.5);
    const bool suddenColorDrop = (emaChroma > 18.0) && (chroma < emaChroma * 0.45) && (sharpness < emaSharpness * 0.70);

    if (completelyFlat || suddenColorDrop) {
        ++badStreak;
        // Chỉ bỏ qua tối đa 4 frame (~0.13s) để tránh rớt gói đơn lẻ;
        // nếu kéo dài hơn (camera bật hồng ngoại hoặc quay sát tường/vật xám lớn) -> chốt mốc mới ngay, không gây đơ
        if (badStreak <= 4) {
            return true;
        }
        emaChroma = chroma;
        emaSharpness = sharpness;
        badStreak = 0;
        return false;
    }

    badStreak = 0;
    emaChroma = 0.85 * emaChroma + 0.15 * chroma;
    emaSharpness = 0.85 * emaSharpness + 0.15 * sharpness;
    return false;
}

// Vẽ 1 khung hình (BGR) vào vùng ảnh RGB đích kèm bounding box và nhãn camera
void renderFrameRegion(cv::Mat& targetRgb,
                       const cv::Mat& bgrSource,
                       const std::vector<const detectcore::Detection*>& detections,
                       const char* camLabel,
                       cv::Mat& resizeScratch,
                       std::string& labelScratch) {
    if (bgrSource.empty()) {
        targetRgb.setTo(cv::Scalar(20, 32, 44));
        if (camLabel) {
            cv::putText(targetRgb, std::string(camLabel) + " - Dang cho tin hieu...",
                        {20, targetRgb.rows / 2}, cv::FONT_HERSHEY_SIMPLEX,
                        0.65, cv::Scalar(160, 180, 200), 1, cv::LINE_AA);
        }
        return;
    }

    const cv::Mat* src = &bgrSource;
    if (bgrSource.cols != targetRgb.cols || bgrSource.rows != targetRgb.rows) {
        cv::resize(bgrSource, resizeScratch, targetRgb.size(), 0.0, 0.0, cv::INTER_LINEAR);
        src = &resizeScratch;
    }
    cv::cvtColor(*src, targetRgb, cv::COLOR_BGR2RGB);

    const float sx = static_cast<float>(targetRgb.cols) / static_cast<float>(bgrSource.cols);
    const float sy = static_cast<float>(targetRgb.rows) / static_cast<float>(bgrSource.rows);

    for (const auto* d : detections) {
        const cv::Rect2f box(d->bbox.x * sx, d->bbox.y * sy,
                             d->bbox.width * sx, d->bbox.height * sy);
        const cv::Rect rect = cv::Rect(box) & cv::Rect(0, 0, targetRgb.cols, targetRgb.rows);
        if (rect.empty()) continue;

        // Lưu ý: targetRgb đang ở hệ màu RGB
        cv::Scalar boxColor(0, 205, 85); // Xanh lá mặc định
        if (d->className == "drone" || d->className == "Drone" || d->className == "uav" || d->className == "UAV") {
            boxColor = cv::Scalar(255, 45, 45); // Đỏ nổi bật cho Drone/UAV
        } else if (d->className == "kite" || d->className == "Kite") {
            boxColor = cv::Scalar(235, 60, 255); // Tím hồng cho Diều
        } else if (d->className == "bird" || d->className == "Bird") {
            boxColor = cv::Scalar(255, 165, 0); // Cam cho Chim
        }

        cv::rectangle(targetRgb, rect, boxColor, 2);
        char confidenceText[32];
        std::snprintf(confidenceText, sizeof(confidenceText), " %.2f", d->confidence);
        labelScratch.assign(d->className, 0, std::min(d->className.size(), std::size_t{96}));
        labelScratch.append(confidenceText);
        int base = 0;
        const auto size = cv::getTextSize(labelScratch, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &base);
        const int tx = std::clamp(rect.x, 0, std::max(0, targetRgb.cols - size.width - 7));
        const int ty = std::max(rect.y - 5, size.height + 5);
        cv::rectangle(targetRgb, cv::Rect(tx, ty - size.height - 4,
                      std::min(size.width + 7, targetRgb.cols - tx), size.height + base + 7),
                      cv::Scalar(37, 49, 66), cv::FILLED);
        cv::putText(targetRgb, labelScratch, {tx + 3, ty}, cv::FONT_HERSHEY_SIMPLEX,
                    0.5, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }

    // Vẽ nhãn nhận biết CAMERA 1 / CAMERA 2 ở góc trên bên trái mỗi khung
    if (camLabel && camLabel[0] != '\0') {
        int base = 0;
        const auto tagSize = cv::getTextSize(camLabel, cv::FONT_HERSHEY_SIMPLEX, 0.55, 2, &base);
        cv::rectangle(targetRgb, cv::Rect(8, 8, tagSize.width + 14, tagSize.height + base + 10),
                      cv::Scalar(20, 32, 46), cv::FILLED);
        cv::rectangle(targetRgb, cv::Rect(8, 8, tagSize.width + 14, tagSize.height + base + 10),
                      cv::Scalar(60, 200, 244), 1);
        cv::putText(targetRgb, camLabel, {15, 8 + tagSize.height + 4},
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(99, 199, 255), 2, cv::LINE_AA);
    }
}

QImage drawSingleImage(const cv::Mat& bgr,
                       const std::vector<const detectcore::Detection*>& detections,
                       const char* camLabel,
                       cv::Mat& previewScratch, std::string& labelScratch) {
    constexpr int maxPreviewSide = 1280;
    int outW = bgr.cols;
    int outH = bgr.rows;
    if (std::max(outW, outH) > maxPreviewSide) {
        const double ratio = static_cast<double>(maxPreviewSide) /
                             static_cast<double>(std::max(outW, outH));
        outW = std::max(1, static_cast<int>(std::lround(outW * ratio)));
        outH = std::max(1, static_cast<int>(std::lround(outH * ratio)));
    }
    QImage image(outW, outH, QImage::Format_RGB888);
    if (image.isNull()) throw std::bad_alloc();
    cv::Mat out(outH, outW, CV_8UC3, image.bits(), static_cast<size_t>(image.bytesPerLine()));
    renderFrameRegion(out, bgr, detections, camLabel, previewScratch, labelScratch);
    return image;
}

// Ghép dọc 2 camera: Nửa trên là Camera 1, nửa dưới là Camera 2
QImage drawDualStackedImage(const cv::Mat& bgr1,
                            const std::vector<const detectcore::Detection*>& dets1,
                            const cv::Mat& bgr2,
                            const std::vector<const detectcore::Detection*>& dets2,
                            cv::Mat& scratch1, cv::Mat& scratch2,
                            std::string& labelScratch) {
    constexpr int targetWidth = 640;
    constexpr int dividerHeight = 3;

    const int h1 = (!bgr1.empty() && bgr1.cols > 0)
        ? std::max(120, static_cast<int>(std::lround(bgr1.rows * (static_cast<double>(targetWidth) / bgr1.cols))))
        : 360;
    const int h2 = (!bgr2.empty() && bgr2.cols > 0)
        ? std::max(120, static_cast<int>(std::lround(bgr2.rows * (static_cast<double>(targetWidth) / bgr2.cols))))
        : 360;

    const int totalHeight = h1 + dividerHeight + h2;
    QImage image(targetWidth, totalHeight, QImage::Format_RGB888);
    if (image.isNull()) throw std::bad_alloc();

    cv::Mat fullOut(totalHeight, targetWidth, CV_8UC3, image.bits(),
                    static_cast<size_t>(image.bytesPerLine()));

    // Vùng nửa trên: CAMERA 1
    cv::Mat topRoi = fullOut(cv::Rect(0, 0, targetWidth, h1));
    renderFrameRegion(topRoi, bgr1, dets1, "CAMERA 1", scratch1, labelScratch);

    // Đường kẻ phân cách ở giữa
    cv::Mat dividerRoi = fullOut(cv::Rect(0, h1, targetWidth, dividerHeight));
    dividerRoi.setTo(cv::Scalar(60, 200, 244));

    // Vùng nửa dưới: CAMERA 2
    cv::Mat bottomRoi = fullOut(cv::Rect(0, h1 + dividerHeight, targetWidth, h2));
    renderFrameRegion(bottomRoi, bgr2, dets2, "CAMERA 2", scratch2, labelScratch);

    return image;
}

bool openCameraCapture(cv::VideoCapture& cap, const QString& rtspPath,
                       const QString& cameraId, int cameraIndex) {
    static std::mutex openMutex;
    std::lock_guard<std::mutex> lock(openMutex);

    const QString cleanUrl = rtspPath.trimmed();
    if (!cleanUrl.isEmpty()) {
        auto setRtspOptions = [](const char* opts) {
#ifdef _WIN32
            qputenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", opts);
#else
            setenv("OPENCV_FFMPEG_CAPTURE_OPTIONS", opts, 1);
#endif
        };

        // 1. Thử kết nối bằng UDP trước (bộ đệm 4MB + hàng đợi sắp xếp gói tin)
        setRtspOptions("rtsp_transport;udp|buffer_size;4194304|reorder_queue_size;128|max_delay;500000|rw_timeout;4000000");
        if (cap.open(cleanUrl.toStdString(), cv::CAP_FFMPEG)) {
            cap.set(cv::CAP_PROP_BUFFERSIZE, 2);
            if (cap.grab()) {
                return true;
            }
            cap.release();
        }

        // 2. Nếu UDP không kết nối được -> tự động chuyển sang TCP
        setRtspOptions("rtsp_transport;tcp|buffer_size;4194304|max_delay;500000|rw_timeout;5000000");
        if (!cap.open(cleanUrl.toStdString(), cv::CAP_FFMPEG)) {
            if (!cap.open(cleanUrl.toStdString(), cv::CAP_ANY)) {
                return false;
            }
        }
        cap.set(cv::CAP_PROP_BUFFERSIZE, 2);
        return true;
    }

#ifdef _WIN32
    if (cameraIndex < 0 || cameraId.isEmpty() || !cap.open(cameraIndex, cv::CAP_DSHOW))
        return false;
#elif defined(__linux__)
    if (!cameraId.startsWith("/dev/video") || !cap.open(cameraId.toStdString(), cv::CAP_V4L2))
        return false;
#else
    return false;
#endif
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    return true;
}
} // namespace

FrameWorker::FrameWorker(Request req, std::shared_ptr<std::atomic_bool> stop,
                         std::shared_ptr<std::atomic_bool> pending)
    : req_(std::move(req)), stop_(std::move(stop)), pending_(std::move(pending)) {}

void FrameWorker::run() {
    try {
        if (stop_->load()) { emit finished(); return; }

        detectcore::DetectCore corePrimary;
        detectcore::DetectCore coreSecondary;

        std::filesystem::path primaryPath = pathOf(req_.modelDirectory);
        corePrimary.loadModel(primaryPath, req_.threads);

        std::filesystem::path parentDir = primaryPath.parent_path();
        std::filesystem::path dronePath = parentDir / "drone_ncnn_model";
        std::filesystem::path yolo26Path = parentDir / "yolo26n_ncnn_model";

        bool hasSecondaryModel = false;
        std::string primaryFolderName = primaryPath.filename().string();
        if (primaryFolderName == "yolo26n_ncnn_model" && std::filesystem::exists(dronePath)) {
            try {
                coreSecondary.loadModel(dronePath, req_.threads);
                hasSecondaryModel = true;
            } catch (...) {}
        } else if (primaryFolderName == "drone_ncnn_model" && std::filesystem::exists(yolo26Path)) {
            try {
                coreSecondary.loadModel(yolo26Path, req_.threads);
                hasSecondaryModel = true;
            } catch (...) {}
        }

        if (stop_->load()) { emit finished(); return; }

        auto isTargetClass = [](const std::string& name) {
            return name == "kite"  || name == "Kite"  ||
                   name == "drone" || name == "Drone" ||
                   name == "bird"  || name == "Bird"  ||
                   name == "uav"   || name == "UAV";
        };

        QStringList classes;
        for (const auto& name : corePrimary.modelInfo().names) {
            if (isTargetClass(name)) {
                QString qName = QString::fromStdString(name);
                if (!classes.contains(qName)) classes.push_back(qName);
            }
        }
        if (hasSecondaryModel) {
            for (const auto& name : coreSecondary.modelInfo().names) {
                if (isTargetClass(name)) {
                    QString qName = QString::fromStdString(name);
                    if (!classes.contains(qName)) classes.push_back(qName);
                }
            }
        }
        emit classesReady(classes, req_.generation);

        auto isClassEnabled = [&](const std::string& className) {
            const int idx = classes.indexOf(QString::fromStdString(className));
            if (idx < 0) return true;
            std::scoped_lock lock(req_.settings->classesMutex);
            return !req_.settings->excludedClasses.contains(idx);
        };

        auto applyCrossModelNMS = [](std::vector<detectcore::Detection>& detections, float iouThreshold) {
            if (detections.empty()) return;
            std::sort(detections.begin(), detections.end(), [](const detectcore::Detection& a, const detectcore::Detection& b) {
                return a.confidence > b.confidence;
            });

            std::vector<detectcore::Detection> result;
            for (const auto& det : detections) {
                bool keep = true;
                for (const auto& kept : result) {
                    float x1 = std::max(det.bbox.x, kept.bbox.x);
                    float y1 = std::max(det.bbox.y, kept.bbox.y);
                    float x2 = std::min(det.bbox.x + det.bbox.width, kept.bbox.x + kept.bbox.width);
                    float y2 = std::min(det.bbox.y + det.bbox.height, kept.bbox.y + kept.bbox.height);

                    float interW = std::max(0.0f, x2 - x1);
                    float interH = std::max(0.0f, y2 - y1);
                    float interArea = interW * interH;

                    float areaA = det.bbox.width * det.bbox.height;
                    float areaB = kept.bbox.width * kept.bbox.height;
                    float unionArea = areaA + areaB - interArea;

                    float iou = (unionArea > 0.0f) ? (interArea / unionArea) : 0.0f;
                    if (iou > iouThreshold) {
                        keep = false;
                        break;
                    }
                }
                if (keep) result.push_back(det);
            }
            detections = std::move(result);
        };

        auto runDualInference = [&](const cv::Mat& frameToProcess) {
            int numThreads = std::max(1, req_.threads / 2);
            const detectcore::Options optionsPrimary{req_.settings->confidence.load(),
                                                      req_.settings->iou.load(), numThreads};
            const detectcore::Options optionsSecondary{req_.settings->confidence.load(),
                                                        req_.settings->iou.load(), numThreads};

            std::vector<detectcore::Detection> combined;
            auto futPrimary = std::async(std::launch::async, [&]() {
                return corePrimary.detect(frameToProcess, optionsPrimary);
            });

            if (hasSecondaryModel) {
                auto resultSecondary = coreSecondary.detect(frameToProcess, optionsSecondary);
                auto resultPrimary = futPrimary.get();
                for (auto& d : resultPrimary.detections) {
                    if (isTargetClass(d.className) && isClassEnabled(d.className))
                        combined.push_back(std::move(d));
                }
                for (auto& d : resultSecondary.detections) {
                    if (isTargetClass(d.className) && isClassEnabled(d.className))
                        combined.push_back(std::move(d));
                }
                applyCrossModelNMS(combined, optionsPrimary.iou);
            } else {
                auto resultPrimary = futPrimary.get();
                for (auto& d : resultPrimary.detections) {
                    if (isTargetClass(d.className) && isClassEnabled(d.className))
                        combined.push_back(std::move(d));
                }
            }
            return combined;
        };

        // 1. CHẾ ĐỘ XỬ LÝ ẢNH TĨNH
        if (req_.source == Source::Image) {
            auto image = openImage(req_.path);
            if (image.empty()) throw std::runtime_error("Không giải mã được ảnh");
            const auto t0 = Clock::now();
            auto combined = runDualInference(image);
            const double inferMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

            std::vector<const detectcore::Detection*> sel;
            for (const auto& d : combined) sel.push_back(&d);
            cv::Mat previewScratch;
            std::string labelScratch;
            FrameMetrics m{2.0, inferMs, 0.2, inferMs + 2.2, 0.0, 0, static_cast<int>(sel.size())};
            emit frameReady(drawSingleImage(image, sel, nullptr, previewScratch, labelScratch), m, req_.generation);
            emit finished();
            return;
        }

        // 2. CHẾ ĐỘ VIDEO FILE
        if (req_.source == Source::Video) {
            cv::VideoCapture cap;
            cap.open(req_.path.toUtf8().constData());
            if (!cap.isOpened()) throw std::runtime_error("Không thể mở file video");

            const double rawFps = cap.get(cv::CAP_PROP_FPS);
            const bool fpsValid = std::isfinite(rawFps) && rawFps > 0.1 && rawFps <= 240.0;
            const double fps = fpsValid ? rawFps : 30.0;
            const double rawCount = cap.get(cv::CAP_PROP_FRAME_COUNT);
            const bool countValid = std::isfinite(rawCount) && rawCount >= 1.0 && rawCount <= 1.0e10;
            const bool seekable = fpsValid && countValid;
            const std::int64_t durationMs = seekable ? static_cast<std::int64_t>(std::ceil(rawCount * 1000.0 / fps)) : 0;
            emit videoOpened(durationMs, seekable, req_.generation);
            if (!req_.playback) throw std::logic_error("Missing video playback controller");
            if (req_.initialVideoPositionMs > 0 && seekable)
                req_.playback->seek(std::min(req_.initialVideoPositionMs, durationMs));

            const auto framePeriod = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0 / fps));
            auto nextFrame = Clock::now();
            std::int64_t shownMs = 0;
            cv::Mat frame, previewScratch;
            std::string labelScratch;
            quint64 dropped = 0;
            auto last = Clock::now();

            while (!stop_->load()) {
                const auto cmd = req_.playback->next(*stop_, nextFrame);
                if (cmd.stop) break;
                if (cmd.seek && seekable) {
                    const auto frameNumber = std::clamp(std::floor(static_cast<long double>(cmd.seekMs) * fps / 1000.0L), 0.0L, static_cast<long double>(rawCount - 1.0));
                    if (cap.set(cv::CAP_PROP_POS_FRAMES, static_cast<double>(frameNumber))) {
                        shownMs = static_cast<std::int64_t>(frameNumber * 1000.0L / fps);
                    }
                }
                if (cmd.seek) {
                    while (pending_->load() && !stop_->load()) QThread::msleep(5);
                }
                if (stop_->load()) break;
                if (!cap.read(frame) || frame.empty()) {
                    if (!stop_->load()) emit videoPosition(durationMs > 0 ? durationMs : shownMs, req_.generation);
                    break;
                }
                const double actualFrame = cap.get(cv::CAP_PROP_POS_FRAMES);
                if (fpsValid && std::isfinite(actualFrame) && actualFrame >= 1.0) {
                    shownMs = static_cast<std::int64_t>((actualFrame - 1.0) * 1000.0 / fps);
                } else if (!cmd.seek) {
                    shownMs += static_cast<std::int64_t>(std::llround(1000.0 / fps));
                }
                if (durationMs > 0) shownMs = std::clamp<std::int64_t>(shownMs, 0, durationMs);

                const auto t0 = Clock::now();
                auto combined = runDualInference(frame);
                const double inferMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

                if (pending_->exchange(true)) { ++dropped; continue; }
                std::vector<const detectcore::Detection*> selected;
                for (const auto& d : combined) selected.push_back(&d);
                const int limit = req_.settings->maxDetections.load();
                if (static_cast<int>(selected.size()) > limit) selected.resize(limit);

                auto image = drawSingleImage(frame, selected, nullptr, previewScratch, labelScratch);
                const auto now = Clock::now();
                const double sec = std::chrono::duration<double>(now - last).count();
                last = now;
                FrameMetrics m{2.0, inferMs, 0.2, inferMs + 2.2, sec > 0.0 ? 1.0 / sec : 0.0,
                               dropped, static_cast<int>(selected.size())};
                emit frameReady(std::move(image), m, req_.generation);
                emit videoPosition(shownMs, req_.generation);
                nextFrame = Clock::now() + framePeriod;
            }
            cap.release();
            emit finished();
            return;
        }

        // 3. CHẾ ĐỘ CAMERA (1 CAMERA HOẶC 2 CAMERA CHIA ĐÔI TRÊN/DƯỚI)
        const QString cleanPath1 = req_.path.trimmed();
        const QString cleanPath2 = req_.path2.trimmed();
        const bool hasCam2 = !cleanPath2.isEmpty() || !req_.cameraId2.isEmpty() || req_.cameraIndex2 >= 0;

        cv::VideoCapture cap1, cap2;
        if (!openCameraCapture(cap1, cleanPath1, req_.cameraId, req_.cameraIndex)) {
            throw std::runtime_error("Không thể mở Camera 1");
        }
        if (hasCam2) {
            if (!openCameraCapture(cap2, cleanPath2, req_.cameraId2, req_.cameraIndex2)) {
                cap1.release();
                throw std::runtime_error("Không thể mở Camera 2");
            }
        }

        std::mutex frameMutex1, frameMutex2;
        cv::Mat latestFrame1, latestFrame2;

        std::mutex detMutex1, detMutex2;
        std::vector<detectcore::Detection> latestDets1, latestDets2;
        std::atomic<double> lastAiInferMs{0.0};

        // Luồng đọc Camera 1 độc lập
        std::thread capThread1([&]() {
            cv::Mat temp;
            double emaChroma = -1.0, emaSharpness = -1.0;
            int badStreak = 0;
            while (!stop_->load()) {
                if (!cap1.read(temp) || temp.empty()) {
                    QThread::msleep(10);
                    continue;
                }
                if (!cleanPath1.isEmpty() && isFrameCorrupted(temp, emaChroma, emaSharpness, badStreak)) {
                    continue;
                }
                std::lock_guard<std::mutex> lock(frameMutex1);
                temp.copyTo(latestFrame1);
            }
        });

        // Luồng đọc Camera 2 độc lập (nếu bật 2 camera)
        std::thread capThread2;
        if (hasCam2) {
            capThread2 = std::thread([&]() {
                cv::Mat temp;
                double emaChroma = -1.0, emaSharpness = -1.0;
                int badStreak = 0;
                while (!stop_->load()) {
                    if (!cap2.read(temp) || temp.empty()) {
                        QThread::msleep(10);
                        continue;
                    }
                    if (!cleanPath2.isEmpty() && isFrameCorrupted(temp, emaChroma, emaSharpness, badStreak)) {
                        continue;
                    }
                    std::lock_guard<std::mutex> lock(frameMutex2);
                    temp.copyTo(latestFrame2);
                }
            });
        }

        // Luồng chạy AI ngầm luân phiên cho Camera 1 và Camera 2 (không làm khựng video)
        std::thread aiThread([&]() {
            int turn = 0;
            while (!stop_->load()) {
                cv::Mat inputFrame;
                int currentCam = 1;

                if (hasCam2 && (turn % 2 == 1)) {
                    std::lock_guard<std::mutex> lock(frameMutex2);
                    if (!latestFrame2.empty()) {
                        inputFrame = latestFrame2.clone();
                        currentCam = 2;
                    }
                }
                if (inputFrame.empty()) {
                    std::lock_guard<std::mutex> lock(frameMutex1);
                    if (!latestFrame1.empty()) {
                        inputFrame = latestFrame1.clone();
                        currentCam = 1;
                    }
                }
                ++turn;

                if (inputFrame.empty()) {
                    QThread::msleep(10);
                    continue;
                }

                const auto t0 = Clock::now();
                auto combined = runDualInference(inputFrame);
                const double inferMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                lastAiInferMs.store(inferMs);

                if (currentCam == 1) {
                    std::lock_guard<std::mutex> lock(detMutex1);
                    latestDets1 = std::move(combined);
                } else {
                    std::lock_guard<std::mutex> lock(detMutex2);
                    latestDets2 = std::move(combined);
                }
                QThread::msleep(2);
            }
        });

        // Luồng chính ghép hình và gửi lên giao diện mượt mà (~30 FPS)
        cv::Mat scratch1, scratch2;
        std::string labelScratch;
        labelScratch.reserve(128);
        quint64 dropped = 0;
        auto lastRender = Clock::now();

        while (!stop_->load()) {
            if (pending_->load()) {
                QThread::msleep(5);
                continue;
            }

            cv::Mat f1, f2;
            {
                std::lock_guard<std::mutex> lock(frameMutex1);
                if (!latestFrame1.empty()) f1 = latestFrame1.clone();
            }
            if (hasCam2) {
                std::lock_guard<std::mutex> lock(frameMutex2);
                if (!latestFrame2.empty()) f2 = latestFrame2.clone();
            }

            if (f1.empty() && (!hasCam2 || f2.empty())) {
                QThread::msleep(10);
                continue;
            }

            const auto renderBegin = Clock::now();
            const int limit = req_.settings->maxDetections.load();

            std::vector<const detectcore::Detection*> sel1;
            {
                std::lock_guard<std::mutex> lock(detMutex1);
                sel1.reserve(latestDets1.size());
                for (const auto& d : latestDets1) sel1.push_back(&d);
                if (static_cast<int>(sel1.size()) > limit) sel1.resize(limit);
            }

            QImage outputImage;
            int totalDetections = static_cast<int>(sel1.size());

            if (hasCam2) {
                std::vector<const detectcore::Detection*> sel2;
                {
                    std::lock_guard<std::mutex> lock(detMutex2);
                    sel2.reserve(latestDets2.size());
                    for (const auto& d : latestDets2) sel2.push_back(&d);
                    if (static_cast<int>(sel2.size()) > limit) sel2.resize(limit);
                }
                totalDetections += static_cast<int>(sel2.size());
                outputImage = drawDualStackedImage(f1, sel1, f2, sel2, scratch1, scratch2, labelScratch);
            } else {
                outputImage = drawSingleImage(f1, sel1, "CAMERA 1", scratch1, labelScratch);
            }

            if (stop_->load()) break;
            if (pending_->exchange(true)) {
                ++dropped;
                continue;
            }

            const auto now = Clock::now();
            const double renderMs = std::chrono::duration<double, std::milli>(now - renderBegin).count();
            const double frameIntervalSec = std::chrono::duration<double>(now - lastRender).count();
            lastRender = now;

            const double aiMs = lastAiInferMs.load();
            const double displayFps = frameIntervalSec > 0.0 ? (1.0 / frameIntervalSec) : 0.0;

            FrameMetrics metrics{renderMs, aiMs, 0.2, renderMs + aiMs, displayFps, dropped, totalDetections};
            emit frameReady(std::move(outputImage), metrics, req_.generation);

            // Giữ nhịp hiển thị ổn định ~30 FPS để tiết kiệm CPU cho AI
            QThread::msleep(25);
        }

        if (capThread1.joinable()) capThread1.join();
        if (capThread2.joinable()) capThread2.join();
        if (aiThread.joinable()) aiThread.join();
        cap1.release();
        if (hasCam2) cap2.release();
    } catch (const std::exception& e) {
        pending_->store(false);
        if (!stop_->load()) emit error(QString::fromUtf8(e.what()), req_.generation);
    }
    emit finished();
}
