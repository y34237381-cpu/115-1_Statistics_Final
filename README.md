# 生態系與氣候對土壤呼吸的影響
以 SRDB v5 全球野外實測資料分析森林與草地

## 研究問題
1. 年均溫（MAT）重疊的範圍內，森林與草地的年土壤呼吸量是否不同？（Welch t 檢定）
2. MAT 與年土壤呼吸量（取自然對數）是否相關？（Bootstrap 信賴區間）
3. 這個相關的強度在森林與草地之間是否不同？（Bootstrap 檢定 Δr）

## 資料
SRDB v5（Jian et al., 2021），NASA ORNL DAAC，DOI: 10.3334/ORNLDAAC/1827

## 檔案
- `analysis.py`：完整分析程式
- `output_figures/`：程式產生的五張圖
- `srdb-data-V5.csv`：原始資料

## 執行
- pip install pandas numpy scipy matplotlib seaborn
- python analysis.py

## 參數
- Bootstrap 次數 B = 10,000，random seed = 42
- Q3 先抽完森林 10,000 次再抽草地 10,000 次，順序改變數字會略有不同

## 注意
讀檔時要設 `keep_default_na=False`。pandas 預設會把字串 "None" 當缺值，
Manipulation 欄位的 "None"（未受人為處理）會全部消失。

## 引用
Jian, J., et al. (2021). A Global Database of Soil Respiration Data, Version 5.0.
ORNL DAAC. https://doi.org/10.3334/ORNLDAAC/1827
