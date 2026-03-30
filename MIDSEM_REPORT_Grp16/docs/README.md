# Mid-Project Review - Group 16
Course: ML for EE (EEE G513)

## Team Members
- Divyansh Singh (2022B4AA0950G)
- Rajat Srivastava (2022B1A81375G)
- Vaidik Shrivastava (2022B1AA1378g)

## Instructor
Professor Shivin Srivastava

## Project Abstract
Title: TinyML-Based Human Activity Recognition Using a 1D Convolutional Neural Network on Arduino Nano 33 BLE Sense

Human Activity Recognition (HAR) enables automatic identification of human movements using data from wearable or embedded sensors. In this project, we implement a TinyML-based Human Activity Recognition system using a one-dimensional Convolutional Neural Network (1D CNN) trained on accelerometer time-series data to classify multiple human activities such as walking, sitting, standing, running, and other common movements.

The trained model is optimized and converted to TensorFlow Lite format for efficient on-device inference on the resource-constrained Arduino Nano 33 BLE Sense. 

## Structure
- `code/`: Contains the python data pipeline (`data_pipeline.py`), model structure (`model.py`), and the training code (`train.py`) as well as the working prototype Arduino Code (`CNN.ino`).
- `docs/`: Project documentation and requirement files.
- `outputs/`: Preliminary plots, training curves, and analysis graphs generated over the course of the project development.

## Setup Instructions
1. Install requirements
```bash
pip install -r docs/requirements.txt
```
2. Navigate to the code directory and run training
```bash
cd code
python train.py
```
This will generate the `model.h` and evaluation plots in the `outputs` directory.
