from pdf2image import convert_from_path
from PIL import Image, ImageEnhance
import cv2
import numpy as np

# Converti il PDF in immagini
pdf_path = 'progetto_td/appunti_edp.pdf'
images = convert_from_path(pdf_path)

processed_images = []
for image in images:
    # Converti PIL Image in numpy array
    image_np = np.array(image)

    # Converti in scala di grigi
    gray = cv2.cvtColor(image_np, cv2.COLOR_BGR2GRAY)

    # Aumenta il contrasto
    alpha = 2.0 # Contrasto
    beta = -160 # Luminosità
    adjusted = cv2.convertScaleAbs(gray, alpha=alpha, beta=beta)

    # Converti di nuovo in PIL Image
    processed_image = Image.fromarray(adjusted)
    processed_images.append(processed_image)

# Salva le immagini processate in un nuovo PDF
processed_images[0].save('output.pdf', save_all=True, append_images=processed_images[1:])
