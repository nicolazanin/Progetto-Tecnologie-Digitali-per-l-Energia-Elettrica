import numpy as np
import matplotlib.pyplot as plt

def ROC(poles, zeros):
    # Calcola la regione di convergenza (ROC) della trasformata Z
    # La ROC è la regione esterna a tutti i poli di W(z)

    # Determina il raggio massimo della ROC
    r_max = np.max(np.abs(poles))

    # Crea una griglia di punti nel piano complesso
    x = np.linspace(-2*r_max, 2*r_max, 500)
    y = np.linspace(-2*r_max, 2*r_max, 500)
    X, Y = np.meshgrid(x, y)
    Z = X + 1j*Y

    # Calcola la distanza dai poli
    distances = np.abs(Z[:, :, np.newaxis] - poles[np.newaxis, np.newaxis, :])

    # La ROC è la regione esterna a tutti i poli
    ROC = np.all(distances > 1e-10, axis=2)

    return ROC

# Esempio di poli e zeri della funzione di trasferimento W(z)
poles = np.array([-5])
zeros = np.array([0])  # Nessun zero

# Calcola la ROC
roc = ROC(poles, zeros)

# Visualizza la ROC
plt.figure(figsize=(8, 6))
plt.imshow(roc, extent=(-2, 2, -2, 2), cmap='binary', origin='lower')
plt.title('Regione di Convergenza (ROC)')
plt.xlabel('Re(z)')
plt.ylabel('Im(z)')
plt.grid(True)
plt.colorbar(label='ROC')
plt.show()
