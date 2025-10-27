import gradio as gr
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Load your trained model
model = load_model("best_retinopathy_model.h5")

# Prediction function
def predict_image(image):
    img = image.convert('RGB')
    w, h = img.size
    min_dim = min(w, h)
    img = img.crop(((w - min_dim) // 2, (h - min_dim) // 2,
                    (w + min_dim) // 2, (h + min_dim) // 2))
    img = img.resize((150, 150))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = float(model.predict(img_array)[0][0])

    if prediction > 0.5:
        label = "✅ No Diabetic Retinopathy Detected"
        confidence = prediction
    else:
        label = "⚠️ Diabetic Retinopathy Detected"
        confidence = 1 - prediction

    return label, round(confidence*100, 2)

# Gradio UI
interface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="pil"),
    outputs=[
        gr.Textbox(label="Prediction"),
        gr.Number(label="Confidence %")
    ],
    title="🔍 Diabetic Retinopathy Detection",
    description="Upload a retinal image to detect Diabetic Retinopathy"
)

# Run locally
if __name__ == "__main__":
    interface.launch(debug=True)
