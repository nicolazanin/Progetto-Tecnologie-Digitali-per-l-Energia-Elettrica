import numpy as np
import matplotlib.pyplot as plt

# Parameters
num_points = 1000  # Number of points
amplitude = 300   # Amplitude of the sine wave
frequency = 65    # Frequency of the sine wave
noise_level = 1  # Level of noise

# Generate time values
t = np.linspace(0, 10, num_points)

# Generate clean sine wave
clean_signal = amplitude * np.sin(2 * np.pi * frequency * t)

# Generate noise
amplitude = amplitude + noise_level * np.random.randn(num_points)

# Generate sporco sine wave
signal = amplitude * np.sin(2 * np.pi * frequency * t)

# Plot
plt.figure(figsize=(10, 6))
plt.plot(t, signal, label='Noisy Signal', color='blue')
plt.plot(t, clean_signal, label='Clean Signal', color='red', linestyle='--')
plt.title('Sine Wave with Noise')
plt.xlabel('Time')
plt.ylabel('Amplitude')
plt.legend()
plt.grid(True)
plt.show()
