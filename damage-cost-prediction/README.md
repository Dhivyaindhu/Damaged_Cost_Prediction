# Damage Cost Prediction System (YOLO + Regression + Streamlit)

## Structure
```
damage-cost-prediction/
├── app.py                     # Streamlit UI (predict / history / model info)
├── requirements.txt
├── data/
│   ├── damage_yolo/           # YOLO-format damage images + labels + data.yaml  (you download this)
│   └── cost_data.csv          # cost table (synthetic now; replace with real quotes later)
├── models/
│   ├── yolo_damage.pt         # produced by train_yolo.py
│   ├── cost_regressor.joblib  # produced by train_regressor.py
│   └── cost_metrics.json
└── src/
    ├── config.py              # class names, segments, paths
    ├── features.py            # detections -> feature row
    ├── make_cost_data.py      # builds data/cost_data.csv
    ├── train_yolo.py          # Model 1: detector
    ├── train_regressor.py     # Model 2: cost regressor
    ├── predict.py             # inference helpers
    └── db.py                  # SQLite prediction history
```

## Workflow
```
 TRAINING                                         DEPLOYED APP
 --------                                         ------------
 damage images + YOLO labels                      user uploads photo + segment + age
        |  train_yolo.py                                  |
        v                                                 v
 yolo_damage.pt  ------------------------------>  YOLO detects damage (class, box, conf)
                                                          |
 cost_data.csv (features + cost)                          v
        |  train_regressor.py                     features.py: counts + area ratio per class
        v                                                 |
 cost_regressor.joblib  ----------------------->  regressor -> cost (INR) +/- MAE range
                                                          |
                                                          v
                                                  show image + cost, save to SQLite
```

## Run
```bash
pip install -r requirements.txt

# 1. Put your YOLO dataset in data/damage_yolo/ (check CLASSES in src/config.py matches data.yaml order)
# 2. Train the detector (use Google Colab GPU; copy the resulting best.pt to models/yolo_damage.pt)
python -m src.train_yolo

# 3. Build cost data and train the regressor
python -m src.make_cost_data
python -m src.train_regressor

# 4. Launch the app
streamlit run app.py
```
