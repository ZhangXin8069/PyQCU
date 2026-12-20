def execute(func, *args, **kwargs):
    return func(*args, **kwargs)

# Example functions for testing
def add(x, y,z,a,c,v):
    return x + y+z+a+c+v

def multiply(x, y, z):
    return x * y * z

result1 = execute(add, 3, 4,357,477,53,732)
result2 = execute(multiply, 2, 3, 5)

print(result1)  # Output 7, equivalent to add(3, 4)
print(result2)  # Output 30, equivalent to multiply(2, 3, 5)

