import numpy as np
import matplotlib.pyplot as plt

# Define your transfer function coefficients in Z-domain
numerator = [1, 0, 0]  # Coefficients of the numerator
denominator = [1, -0.5, 0.5]  # Coefficients of the denominator

# Generate grid of complex numbers for evaluation
x = np.linspace(-2, 2, 100)  # Real part
y = np.linspace(-2, 2, 100)  # Imaginary part
X, Y = np.meshgrid(x, y)
Z = X + 1j * Y

# Evaluate the transfer function at each point in the complex plane
numerator_eval = np.polyval(numerator, Z)
denominator_eval = np.polyval(denominator, Z)
transfer_function = numerator_eval / denominator_eval

# Calculate the magnitude of the transfer function
magnitude = np.abs(transfer_function)

# Plot the magnitude response in the complex plane
fig = plt.figure(figsize=(10, 6))
ax = fig.add_subplot(111, projection='3d')

# Plot
surf = ax.plot_surface(X, Y, magnitude, cmap='viridis')
fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)

# Set labels
ax.set_xlabel('Real')
ax.set_ylabel('Imaginary')
ax.set_zlabel('Magnitude')
ax.set_title('Magnitude Response in Complex Plane')

plt.show()


