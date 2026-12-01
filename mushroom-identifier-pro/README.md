# MycoGuard Pro (`mushroom-identifier`)

> **安全提醒：任何蘑菇辨識結果都唔可以當食用依據。**  
> **Safety Warning: Never use any mushroom identification result as a basis for eating.**

一個可零伺服器部署到 **GitHub Pages** 嘅單一 HTML 專業蘑菇辨識網頁應用，結合 **BioCLIP 2** 零樣本神經網絡推理、多尺度前景顯著性電腦視覺引擎、**IndexedDB Few-Shot 自訂圖庫**、**四級危險優先與致命相似種警告**、粵／普／英三語介面、語音播報及可選 DeepSeek 專家文字分析。

## 主要功能

1. **雙引擎架構（即時可用 ＋ BioCLIP 2 升級）**
   - **即時 CV 引擎**：零下載即刻運作，採用 112×112 前景顯著性加權（壓低泥土／枯葉背景干擾）、HSV 色相直方圖、Uniform LBP 紋理、HOG 輪廓與上中下空間分區，並透過自訂圖庫自動學習 Fisher-ratio 特徵權重。
   - **BioCLIP 2 ONNX 引擎（WebGPU / WASM）**：經 `onnxruntime-web` 直接由 Hugging Face 載入 `imageomics/bioclip-2`（ViT-L/14, 768-dim, MIT License）ONNX 模型，支援 224×224 CLIP 標準前處理、載入預計算 `fp16 .bin` 物種向量，以及瀏覽器端自動快取。
2. **臨床級四級危險優先決策（Danger-First Safety Gate）**
   - 四級毒性分類：**致命 (`deadly`)**、**有毒 (`toxic`)**、**可食 (`edible`)**、**未知／藥用 (`unknown`)**。
   - 內置 **36 種** 華南／港澳及全球重點菌類圖鑑（涵蓋致命鵝膏、灰花紋鵝膏、裂皮鵝膏、綠褶菇、亞稀褶紅菇、紋緣盔孢傘、肉褐鱗環柄菇等高危毒菇）。
   - **不確定門檻**：信心不足或頭兩名差距過細時自動標示「不確定」。
   - **致命相似種與形態三聯徵警示**：即使首選為可食菌類（如草菇、雞油菌、雙孢蘑菇），只要 Top-5 包含毒菇或現場特徵符合「白褶＋菌環＋菌托」致命三聯徵，系統會強制升級紅色高危警告。
3. **Few-Shot 自訂圖庫（IndexedDB + `library.json`）**
   - 用戶可隨時上傳本地蘑菇相片加入現有或新增自訂物種，支援匯入／匯出 `library.json`。
4. **可選 DeepSeek 專家分析與語音播報**
   - API Key 完全由用戶喺瀏覽器「引擎與設定」頁自行輸入，**絕不寫入程式碼、README 或任何 Git commit**。

## 專案結構

```text
mushroom-identifier-pro/
├── index.html                        # 完整單一 HTML Pro 網頁應用（直接發佈至 GitHub Pages）
├── README.md                         # 專案說明與部署指南
├── MycoGuard_BioCLIP2_Colab.ipynb    # 一鍵 Google Colab GPU 筆記本（生成 2,000+ 種 .bin 向量）
├── precompute_bioclip2_embeddings.py # 本機 Python 預計算與 iNaturalist 準確率評測腳本
└── tests/
    └── test_core.mjs                 # 自動化核心數學與危險優先決策單元測試
```

## 快速部署到 GitHub Pages (`Bonho513/mushroom-identifier`)

```bash
git init
git add index.html README.md MycoGuard_BioCLIP2_Colab.ipynb precompute_bioclip2_embeddings.py tests/
git commit -m "feat: release MycoGuard Pro mushroom identifier"
git branch -M main
git remote add origin https://github.com/Bonho513/mushroom-identifier.git
git push -u origin main
```

推送後到 GitHub Repository 的 **Settings → Pages → Build and deployment → Deploy from a branch (`main` / `/root`)**，約 1 分鐘後即可透過 `https://bonho513.github.io/mushroom-identifier/` 使用。

## 擴充至 2,000+ 物種（Google Colab 一鍵免費 GPU）

1. 將 `MycoGuard_BioCLIP2_Colab.ipynb` 上傳至 [Google Colab](https://colab.research.google.com/)。
2. 選擇 **執行階段 → 變更執行階段類型 → T4 GPU**，然後按「全部執行」。
3. 下載自動產出的 `bioclip2_fungi_fp16.bin` 與 `taxa_manifest.json`，到網頁的「引擎與設定」頁載入即可。

## 執行自動化測試

```bash
node tests/test_core.mjs
```

## 已整合同學收集真實數據集（285 張相片 · 39 個物種）

- **樂希**（10 種，84 張）：平菇、杏鮑菇、毒鵝膏菌（致命）、火焰茸（致命）、肉褐鱗環柄菇（致命）、茯苓、草菇、豹斑鵝膏（有毒）、雞樅菌、黑木耳
- **冠霖**（17 種，162 張有效相片，已自動過濾 1 個 `.crdownload` 與 1 個 `.avif`）：冬蟲夏草、大鹿花菌（致命）、榛蘑、毒蠅傘（有毒）、靈芝、猴頭菇、白毒傘（致命）、白霜杯傘（致命）、秋盔孢傘（致命）、竹蓀、紫星菌 *Sarcosphaera coronaria*（有毒）、紅菇、羊肚菌、茶樹菇、金針菇、銀耳、香菇
- **同學批次 3**（12 種，39 張）：木蹄層孔菌、梭形擬鎖瑚菌、煙管菌、白栓菌、硫磺菌、紫芝、紅緣層孔菌、苦白蹄、葡萄狀枝瑚菌、血紅栓菌、裂蹄熱帶孔菌、雷丸
- **留一法交叉驗證（LOOCV, 39 類純 26 維 CV 基線）**：Top-1 = 13.0%、Top-5 = 44.6%（隨機基線 2.6% / 12.8%）；載入 BioCLIP 2 ONNX 後可進一步升級至 768 維深度神經網絡向量融合。
