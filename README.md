# PCB-MissingComponent-YOLO

以 **YOLO11n-cls** 訓練的 PCB 產線缺件分類模型,判斷組裝完成的 PCB 板是否缺漏元件或關鍵子板。

## 任務與類別

4 類影像分類:

| 類別 | 說明 |
|---|---|
| `complete` | 全元件,組裝完整 |
| `missing_component` | 缺元件 |
| `missing_green_board` | 缺綠色小板 |
| `missing_blue_board` | 缺藍色小板 |

## 資料集

原始訓練影像為產線實拍照片,屬於客戶端專案資料,**不隨本 repo 公開**。本 repo 僅釋出訓練好的模型權重與訓練程式碼。

若你有自己的資料,依 `class 名稱/*.jpg` 的資料夾結構整理後,可用 `prepare_dataset.py` 切分 train/val:

```bash
python prepare_dataset.py --src /path/to/raw_dataset --dst dataset
python train.py --data dataset --epochs 50 --imgsz 224
```

## 模型

- Backbone: `yolo11n-cls`(Ultralytics),1.53M 參數
- 訓練:50 epochs,224×224,CPU 訓練約 8.6 分鐘
- 權重:[`weights/best.pt`](weights/best.pt)(3.19MB)

## 效能(內部驗證集)

- Top-1 Accuracy:**100%**(驗證集 60 張)
- Val Loss:0.0000373

> ⚠️ **注意**:驗證集僅 60 張、來自同一批產線影像,樣本量小且類別間視覺差異明顯(有無特定顏色子板),100% 準確率不代表可直接類推到不同光線/角度/機種的真實產線場景。實際部署前建議以更大規模、更多樣的資料重新驗證。

訓練曲線與混淆矩陣見 [`results/`](results)。

## 推論

```python
from ultralytics import YOLO

model = YOLO("weights/best.pt")
result = model("path/to/image.jpg")
print(result[0].probs.top1, result[0].names[result[0].probs.top1])
```

## License

Apache License 2.0,詳見 [LICENSE](LICENSE)。
