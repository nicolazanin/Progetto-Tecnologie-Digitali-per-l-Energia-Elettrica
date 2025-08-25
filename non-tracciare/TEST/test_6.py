import sympy as sp

# Definiamo le variabili simboliche
x, y = sp.symbols('x y')

# Definiamo un'espressione simbolica
expr = x**2 + 2*x*y + y**2

# Stampiamo l'espressione
print("Espressione originale:", expr)

# Eseguiamo una semplice operazione di semplificazione
simplified_expr = sp.simplify(expr)

# Stampiamo l'espressione semplificata
print("Espressione semplificata:", simplified_expr)

# Risolviamo un'equazione simbolica
eq = sp.Eq(expr, 0)
solutions = sp.solve(eq, x)

# Stampiamo le soluzioni dell'equazione
print("Soluzioni dell'equazione:", solutions)