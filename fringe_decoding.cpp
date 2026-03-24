#include <opencv2/opencv.hpp>
#include <iostream>
#include <cmath>
#include <vector>
#include <filesystem>
#include <algorithm>
#include <numeric>
#include <iomanip>
using namespace cv;
using namespace std;
namespace fs = std::filesystem;

// ====================== 核心参数定义 ======================
const double PI = 3.141592653589793;
const double TWOPI = 2.0 * PI;
const int PROJ_WIDTH = 912;   
const int PROJ_HEIGHT = 1140; 
const int FREQ_COUNT = 5;      // 五频
const int PHASE_STEP_4 = 4;    // 前4频：四步相移
const int PHASE_STEP_8 = 8;    // 第5频：八步相移
const float MIN_T = 15;        // 最小周期（对应最高频）
const float MAX_T = 300;       // 最大周期（对应最低频）

// 全局变量：垂直条纹的周期数组（基于宽度计算）
vector<float> periods_V; 

// ====================== 简化正弦性验证函数 ======================
void verifyVerticalStripeSinusoid(const Mat& vertical_img, int row = -1, int freq_idx = 0) {
    if (vertical_img.channels() != 1) {
        cerr << "❌ 输入图像必须是单通道灰度图" << endl;
        return;
    }
    
    // 默认取中间行
    if (row < 0 || row >= vertical_img.rows) {
        row = vertical_img.rows / 2;
        cout << "ℹ️  使用默认行：" << row << "（图像中间行）" << endl;
    }
    
    // 提取该行的灰度值
    vector<float> x, y;
    for (int col = 0; col < vertical_img.cols; col++) {
        float val = static_cast<float>(vertical_img.at<uchar>(row, col));
        x.push_back(static_cast<float>(col));
        y.push_back(val);
    }
    
    if (x.empty()) {
        cerr << "❌ 该行无有效像素" << endl;
        return;
    }
    
    // 简单计算振幅和直流分量
    float y_max = *max_element(y.begin(), y.end());
    float y_min = *min_element(y.begin(), y.end());
    float A_est = (y_max - y_min) / 2.0f;  // 估计振幅
    float B_est = (y_max + y_min) / 2.0f;  // 估计直流分量
    
    // 计算周期（通过过零点检测）
    vector<int> zero_crossings;
    for (int i = 1; i < y.size(); i++) {
        if ((y[i-1] > B_est && y[i] <= B_est) || (y[i-1] < B_est && y[i] >= B_est)) {
            zero_crossings.push_back(i);
        }
    }
    
    // 输出验证结果
    cout << "\n==================== 垂直条纹正弦性验证（频率" << freq_idx << "，行" << row << "） ====================" << endl;
    cout << fixed << setprecision(2);
    cout << "实测振幅 A = " << A_est << " (理论值≈127)" << endl;
    cout << "实测直流分量 B = " << B_est << " (理论值≈128)" << endl;
    
    if (zero_crossings.size() >= 2) {
        float avg_period = 0;
        for (int i = 1; i < zero_crossings.size(); i++) {
            avg_period += (zero_crossings[i] - zero_crossings[i-1]) * 2.0f; // 过零点间隔×2=完整周期
        }
        avg_period /= (zero_crossings.size() - 1);
        cout << "实测周期 T ≈ " << avg_period << " 像素" << endl;
        cout << "正弦性判定：";
        
        // 简单判断：振幅是否接近127，直流是否接近128
        if (fabs(A_est - 127.0f) < 20.0f && fabs(B_est - 128.0f) < 20.0f) {
            cout << "✅ 基本符合正弦分布" << endl;
        } else {
            cout << "⚠️  可能存在问题，建议检查" << endl;
        }
    } else {
        cout << "❌ 过零点不足，无法计算周期" << endl;
    }
    cout << "======================================================================================" << endl;
}

// ====================== 相机标定函数（不变）======================
bool loadCameraCalibration(const string& calib_file_path, Mat& K, Mat& D) {
    if (!fs::exists(calib_file_path)) {
        cerr << "❌ 标定文件不存在：" << calib_file_path << endl;
        return false;
    }

    FileStorage fs(calib_file_path, FileStorage::READ);
    if (!fs.isOpened()) {
        cerr << "❌ 无法打开标定文件：" << calib_file_path << endl;
        return false;
    }

    fs["camera_matrix"] >> K;
    fs["distortion_coefficients"] >> D;
    fs.release();

    if (K.empty() || D.empty()) {
        cerr << "❌ 标定文件中未找到有效的内参/畸变系数" << endl;
        return false;
    }

    cout << "✅ 成功读取相机标定参数" << endl;
    return true;
}

Mat undistortImage(const Mat& src, const Mat& K, const Mat& D) {
    Mat undistorted;
    Mat map1, map2;
    Size img_size = src.size();
    initUndistortRectifyMap(K, D, Mat(), K, img_size, CV_16SC2, map1, map2);
    remap(src, undistorted, map1, map2, INTER_LINEAR);
    return undistorted;
}

// ====================== 垂直条纹周期计算 ======================
void generateVerticalPeriodArray() {
    periods_V.resize(FREQ_COUNT);
    
    // 垂直条纹：相位随X变化，周期基于宽度计算
    vector<float> freqs_V(FREQ_COUNT);
    float min_freq = (float)PROJ_WIDTH / MAX_T;  
    float max_freq = (float)PROJ_WIDTH / MIN_T;  
    float step = pow(max_freq / min_freq, 1.0f/(FREQ_COUNT-1));  

    freqs_V[0] = min_freq;                
    freqs_V[1] = min_freq * step;         
    freqs_V[2] = min_freq * step * step;  
    freqs_V[3] = min_freq * step * step * step;  
    freqs_V[4] = max_freq;                
    
    cout << "垂直条纹五频详情（基于宽度" << PROJ_WIDTH << "像素）：" << endl;
    for (int i = 0; i < FREQ_COUNT; i++) {
        periods_V[i] = PROJ_WIDTH / freqs_V[i];
        cout << "  频率" << i << ": 频率=" << freqs_V[i] 
             << " → 周期=" << periods_V[i] << "像素" << endl;
    }
}

// ====================== 相位解码函数（垂直条纹专用）======================
Mat decodeFourStepPhase(const vector<Mat>& imgs) {
    if (imgs.size() != PHASE_STEP_4) throw runtime_error("四步相移需要4张图");
    
    int rows = imgs[0].rows, cols = imgs[0].cols;
    Mat phase(rows, cols, CV_32FC1, Scalar(0));
    
    for (int y = 0; y < rows; y++) {
        const float* I1 = imgs[0].ptr<float>(y); // V1
        const float* I2 = imgs[1].ptr<float>(y); // V2
        const float* I3 = imgs[2].ptr<float>(y); // V3
        const float* I4 = imgs[3].ptr<float>(y); // V4
        float* pPhase = phase.ptr<float>(y);
        
        for (int x = 0; x < cols; x++) {
            // 垂直条纹的四步相移公式
            float numerator = I4[x] - I2[x];     // I4 - I2
            float denominator = I3[x] - I1[x];   // I1 - I3
            
            if (fabs(denominator) < 1e-8) {
                denominator = 1e-8 * (denominator >= 0 ? 1 : -1);
            }
            
            float phi = atan2(numerator, denominator); 
            if (phi < 0) phi += TWOPI;
            pPhase[x] = phi;
        }
    }
    return phase;
}

Mat decodeEightStepPhase(const vector<Mat>& imgs) {
    if (imgs.size() != PHASE_STEP_8) throw runtime_error("八步相移需要8张图");
    
    int rows = imgs[0].rows, cols = imgs[0].cols;
    Mat phase(rows, cols, CV_32FC1, Scalar(0));
    
    // 八步相移的相移量
    vector<float> phases_8step = {0.0f, PI/4, PI/2, 3*PI/4, PI, 5*PI/4, 3*PI/2, 7*PI/4};
    
    for (int y = 0; y < rows; y++) {
        float* pPhase = phase.ptr<float>(y);
        for (int x = 0; x < cols; x++) {
            float sum_sin = 0, sum_cos = 0;
            for (int i = 0; i < PHASE_STEP_8; i++) {
                float theta = phases_8step[i];
                sum_sin += imgs[i].ptr<float>(y)[x] * sin(theta);
                sum_cos += imgs[i].ptr<float>(y)[x] * cos(theta);
            }
            
            if (fabs(sum_cos) < 1e-8) {
                sum_cos = 1e-8 * (sum_cos >= 0 ? 1 : -1);
            }
            
            // 垂直条纹的八步相移公式
            float phi = atan2(-sum_sin, sum_cos);
            if (phi < 0) phi += TWOPI;
            pPhase[x] = phi;
        }
    }
    return phase;
}

Mat calculateModulationMask(const vector<Mat>& imgs) {
    int rows = imgs[0].rows, cols = imgs[0].cols;
    Mat mask = Mat::ones(rows, cols, CV_8UC1) * 255;
    const double MOD_THRESHOLD = 0.1;  // 调制度阈值
    
    // 计算调制度
    Mat max_img = Mat::zeros(rows, cols, CV_32F);
    Mat min_img = Mat::ones(rows, cols, CV_32F) * 255;
    for (const Mat& img : imgs) {
        max(max_img, img, max_img);
        min(min_img, img, min_img);
    }

    for (int y = 0; y < rows; y++) {
        uchar* pMask = mask.ptr<uchar>(y);
        float* pMax = max_img.ptr<float>(y);
        float* pMin = min_img.ptr<float>(y);
        
        for (int x = 0; x < cols; x++) {
            float mod = (pMax[x] - pMin[x]) / (pMax[x] + pMin[x] + 1e-8);
            if (mod < MOD_THRESHOLD) {
                pMask[x] = 0;  // 低调制度区域标记为无效
            }
        }
    }
    return mask;
}

Mat unwrapFiveFrequencyPhase(const vector<Mat>& folded_phases, const Mat& mask) {
    if (folded_phases.size() != FREQ_COUNT) throw runtime_error("需要5个频率的折叠相位");
    if (periods_V.size() != FREQ_COUNT) throw runtime_error("周期数组长度需为5");
    
    int rows = folded_phases[0].rows, cols = folded_phases[0].cols;
    Mat absolute_phase = folded_phases[0].clone(); // 从最低频开始
    
    for (int freq_idx = 1; freq_idx < FREQ_COUNT; freq_idx++) {
        float period_low = periods_V[freq_idx-1];
        float period_high = periods_V[freq_idx];
        float freq_ratio = period_high / period_low;  // 频率比 = 低周期/高周期
        
        cout << "展开频率" << freq_idx-1 << "→" << freq_idx 
             << "，周期比=" << freq_ratio 
             << "（" << period_low << "→" << period_high << "）" << endl;
        
        for (int y = 0; y < rows; y++) {
            const float* pHigh = folded_phases[freq_idx].ptr<float>(y);
            float* pAbs = absolute_phase.ptr<float>(y);
            const uchar* pMask = mask.ptr<uchar>(y);
            
            // 找到该行第一个有效像素
            int first_x = 0;
            while (first_x < cols && pMask[first_x] == 0) first_x++;
            if (first_x >= cols) continue;
            
            // 计算初始整数k
            float phi_low = fmod(pAbs[first_x], TWOPI);
            phi_low = phi_low < 0 ? phi_low + TWOPI : phi_low;
            float phi_high = fmod(pHigh[first_x], TWOPI);
            phi_high = phi_high < 0 ? phi_high + TWOPI : phi_high;
            
            int k = round( (phi_low - phi_high * freq_ratio) / TWOPI );
            
            // 逐像素展开
            for (int x = 0; x < cols; x++) {
                if (pMask[x] == 0) continue;
                
                float pl = fmod(pAbs[x], TWOPI);
                pl = pl < 0 ? pl + TWOPI : pl;
                float ph = fmod(pHigh[x], TWOPI);
                ph = ph < 0 ? ph + TWOPI : ph;
                
                float abs_ph = ph + k * TWOPI;
                
                // 相位连续性校正
                if (x > 0 && pMask[x-1] == 255) {
                    float diff = abs_ph - pAbs[x-1];
                    if (diff < -PI) {
                        k += 1;
                        abs_ph = ph + k * TWOPI;
                    } else if (diff > PI) {
                        k -= 1;
                        abs_ph = ph + k * TWOPI;
                    }
                }
                
                pAbs[x] = abs_ph;
            }
        }
        cout << "✅ 完成频率" << freq_idx-1 << "→频率" << freq_idx << "的相位展开" << endl;
    }
    
    return absolute_phase;
}

Mat createPhaseDisplay(const Mat& phase, const Mat& mask, bool is_wrapped = false) {
    int rows = phase.rows, cols = phase.cols;
    Mat display = Mat::zeros(rows, cols, CV_8UC1);
    
    if (is_wrapped) {
        // 折叠相位：直接映射到0-255
        phase.convertTo(display, CV_8U, 255.0/TWOPI);
    } else {
        // 绝对相位：只对物体区域（mask=255）做归一化
        Mat phase_obj;
        phase.copyTo(phase_obj, mask); // 只保留物体区域的相位
        double min_val, max_val;
        minMaxLoc(phase_obj, &min_val, &max_val);
        
        if (fabs(max_val - min_val) > 1e-8) {
            for (int y = 0; y < rows; y++) {
                const float* pPhase = phase.ptr<float>(y);
                uchar* pDisplay = display.ptr<uchar>(y);
                const uchar* pMask = mask.ptr<uchar>(y);
                for (int x = 0; x < cols; x++) {
                    if (pMask[x] == 255) {
                        // 只对物体区域归一化
                        float normalized = (pPhase[x] - min_val) / (max_val - min_val);
                        normalized = max(0.0f, min(1.0f, normalized));
                        pDisplay[x] = static_cast<uchar>(normalized * 255.0f);
                    } else {
                        // 背景区域设为中灰色（方便区分）
                        pDisplay[x] = 128;
                    }
                }
            }
        }
    }
    
    display.setTo(0, mask == 0);
    return display;
}
// ====================== 主函数 ======================
int main() {
    try {
        system("chcp 65001");
        cout << "=== 垂直条纹五频相移解码程序 ===" << endl;
        
        // 1. 加载相机标定参数（如果需要）
        Mat K, D;
        string calib_file_path = "D:/PythonProject1/calibration_data/camera_params.txt";
        bool use_calibration = false;
        
        if (fs::exists(calib_file_path)) {
            if (loadCameraCalibration(calib_file_path, K, D)) {
                use_calibration = true;
                cout << "✅ 使用相机标定参数进行去畸变" << endl;
            }
        } else {
            cout << "ℹ️  未找到标定文件，跳过畸变校正" << endl;
        }
        
        // 2. 生成垂直条纹周期数组
        generateVerticalPeriodArray();
        
        // 3. 配置路径
        string baseDir = "D:/PythonProject1/measured_object/duck/"; 
        string outputDir = "D:/PythonProject1/measured_object/";
        fs::create_directories(outputDir);
        
        // 4. 加载条纹图
        cout << "\n📥 加载垂直条纹图..." << endl;
        vector<vector<Mat>> freq_imgs(FREQ_COUNT);
        int img_idx = 1;
        Mat first_stripe_img; // 保存第一个条纹图用于正弦性验证
        
        // 前4频：四步相移（V1-V16）
        for (int freq = 0; freq < 4; freq++) {
            vector<Mat> phase_imgs;
            for (int step = 0; step < PHASE_STEP_4; step++) {
                string imgPath = baseDir + "V" + to_string(img_idx) + ".bmp";
                Mat img = imread(imgPath, IMREAD_GRAYSCALE);
                if (img.empty()) {
                    cerr << "❌ 无法读取：" << imgPath << endl;
                    return -1;
                }
                
                // 保存第一个条纹图用于正弦性验证
                if (freq == 0 && step == 0) {
                    first_stripe_img = img.clone();
                }
                
                // 去畸变（如果可用）
                Mat img_processed;
                if (use_calibration) {
                    img_processed = undistortImage(img, K, D);
                } else {
                    img_processed = img.clone();
                }
                
                // 转换为浮点型
                Mat img_float;
                img_processed.convertTo(img_float, CV_32F);
                phase_imgs.push_back(img_float);
                
                cout << "✅ 加载：" << imgPath << "（尺寸：" << img.cols << "×" << img.rows << "）" << endl;
                img_idx++;
            }
            freq_imgs[freq] = phase_imgs;
        }
        
        // 第5频：八步相移（V17-V24）
        vector<Mat> phase_imgs_8step;
        for (int step = 0; step < PHASE_STEP_8; step++) {
            string imgPath = baseDir + "V" + to_string(img_idx) + ".bmp";
            Mat img = imread(imgPath, IMREAD_GRAYSCALE);
            if (img.empty()) {
                cerr << "❌ 无法读取：" << imgPath << endl;
                return -1;
            }
            
            Mat img_processed;
            if (use_calibration) {
                img_processed = undistortImage(img, K, D);
            } else {
                img_processed = img.clone();
            }
            
            Mat img_float;
            img_processed.convertTo(img_float, CV_32F);
            phase_imgs_8step.push_back(img_float);
            
            cout << "✅ 加载：" << imgPath << "（尺寸：" << img.cols << "×" << img.rows << "）" << endl;
            img_idx++;
        }
        freq_imgs[4] = phase_imgs_8step;
        
        // 5. 正弦性验证（仅验证第一个条纹）
        cout << "\n🔍 正弦性验证（第一个垂直条纹）..." << endl;
        if (!first_stripe_img.empty()) {
            verifyVerticalStripeSinusoid(first_stripe_img, first_stripe_img.rows/2, 0);
        }
        
        // 6. 解码折叠相位
        cout << "\n🔍 解码折叠相位..." << endl;
        vector<Mat> folded_phases(FREQ_COUNT);
        Mat mask_combined = Mat::ones(freq_imgs[0][0].size(), CV_8UC1) * 255;
        
        for (int freq = 0; freq < 4; freq++) {
            folded_phases[freq] = decodeFourStepPhase(freq_imgs[freq]);
            Mat mask = calculateModulationMask(freq_imgs[freq]);
            bitwise_and(mask_combined, mask, mask_combined);
            cout << "✅ 频率" << freq << "（四步相移）折叠相位解码完成" << endl;
        }
        
        folded_phases[4] = decodeEightStepPhase(freq_imgs[4]);
        Mat mask_8step = calculateModulationMask(freq_imgs[4]);
        bitwise_and(mask_combined, mask_8step, mask_combined);
        cout << "✅ 频率4（八步相移）折叠相位解码完成" << endl;
        
        // 7. 五频相位展开
        cout << "\n📈 五频相位展开..." << endl;
        Mat absolute_phase = unwrapFiveFrequencyPhase(folded_phases, mask_combined);
        
        // 8. 保存和显示结果
        cout << "\n💾 保存结果文件..." << endl;
        
        // 保存折叠相位图（第5频，最高频）
        Mat folded_display = createPhaseDisplay(folded_phases[4], mask_combined, true);
        imwrite(outputDir + "vertical_folded_phase_freq4.bmp", folded_display);
        cout << "✅ 折叠相位图已保存：" << outputDir << "vertical_folded_phase_freq4.bmp" << endl;
        
        // 保存绝对相位图
        Mat absolute_display = createPhaseDisplay(absolute_phase, mask_combined, false);
        imwrite(outputDir + "absolute_phase.bmp", absolute_display);
        cout << "✅ 绝对相位图已保存：" << outputDir << "absolute_phase.bmp" << endl;
        
        // 保存原始相位数据
        FileStorage fs_phase(outputDir + "absolute_phase.yml", FileStorage::WRITE);
        fs_phase << "absolute_phase" << absolute_phase;
        fs_phase.release();
        cout << "✅ 原始相位数据已保存：" << outputDir << "absolute_phase.yml" << endl;
        
        // 9. 显示结果
        imshow("折叠相位（频率4）", folded_display);
        imshow("绝对相位", absolute_display);
        
        namedWindow("折叠相位（频率4）", WINDOW_NORMAL);
        namedWindow("绝对相位", WINDOW_NORMAL);
        resizeWindow("折叠相位（频率4）", 600, 600);
        resizeWindow("绝对相位", 600, 600);
        
        cout << "\n=== 🎉 垂直条纹解码完成 ===" << endl;
        cout << "输出文件：" << endl;
        cout << "1. 折叠相位图：vertical_folded_phase_freq4.bmp" << endl;
        cout << "2. 绝对相位图：absolute_phase.bmp" << endl;
        cout << "3. 原始相位数据：absolute_phase.yml" << endl;
        
        waitKey(0);
        destroyAllWindows();
        return 0;
        
    } catch (const exception& e) {
        cerr << "❌ 程序出错: " << e.what() << endl;
        return -1;
    }
}