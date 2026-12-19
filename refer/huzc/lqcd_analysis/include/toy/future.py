def execute(func, *args, **kwargs):
    return func(*args, **kwargs)

# 示例函数，用于测试
def add(x, y,z,a,c,v):
    return x + y+z+a+c+v

def multiply(x, y, z):
    return x * y * z

result1 = execute(add, 3, 4,357,477,53,732)
result2 = execute(multiply, 2, 3, 5)

print(result1)  # 输出 7，等价于 add(3, 4)
print(result2)  # 输出 30，等价于 multiply(2, 3, 5)

