from flask import Flask
from flask_cors import CORS
from .routes import bp
from .models import HeartDiseasePredictor

def create_app():
    app = Flask(__name__)
    CORS(app)  # This will allow all domains to make requests
    app.register_blueprint(bp)

    # Create an instance of HeartDiseasePredictor
    # This will train the model and generate the files
    predictor = HeartDiseasePredictor()

    return app
