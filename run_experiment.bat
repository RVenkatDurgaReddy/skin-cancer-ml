@echo off
echo ===================================================
echo 🚀 STARTING FULL MEDICAL AI EXPERIMENT
echo ===================================================

echo.
echo [Step 1/3] Training Hybrid ViT Model (Model A)...
python src/train.py --model_type hybrid_vit --epochs 10 --batch_size 32
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 2/3] Training DenseNet201 Model (Model B)...
python src/train.py --model_type densenet201 --epochs 10 --batch_size 32
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo [Step 3/3] Running Ensemble Prediction & Generating Reports...
python src/ensemble_predict.py
python src/plot_metrics.py

echo.
echo ===================================================
echo ✅ EXPERIMENT COMPLETE!
echo Results saved:
echo  - confusion_matrix.png
echo  - training_metrics.png
echo  - history_hybrid_vit.csv
echo  - history_densenet201.csv
echo ===================================================
pause
