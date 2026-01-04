# Heart Disease Predictor

This is a Flask application that predicts the probability of heart disease based on several factors.

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## Setup Instructions

1. **Extract the zip file**: Extract the zip file to your preferred location on your local machine.

2. **Open Command Prompt**: Navigate to the project directory in the Command Prompt.

3. **Create a virtual environment**: Create a virtual environment using the following command:

    ```bash
    python -m venv venv
    ```

4. **Activate the virtual environment**: Activate the virtual environment using the following command:

    ```bash
    .\venv\Scripts\activate
    ```

5. **Install the dependencies**: Install the necessary Python libraries using the `requirements.txt` file with the following command:

    ```bash
    pip install -r requirements.txt
    ```

6. **Run the application**: Finally, you can run the application using the following command:

    ```bash
    python main.py
    ```

The application should now be running at `http://127.0.0.1:5000`.

## Usage

You can make a POST request to the `/predict` endpoint with the necessary data to get a prediction.