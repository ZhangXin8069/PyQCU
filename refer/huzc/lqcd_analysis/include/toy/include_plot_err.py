import matplotlib
import matplotlib.pyplot as plt
from matplotlib import style



x=[1]

y=10
y_err = [[0.1],[0.2]]

color = "red"
def plot_err(x,y,err):
    plt.errorbar(x, y, xerr=[[err[0]],[err[1]]], fmt='o', capsize=5,color=color)
    plt.errorbar(x, y, xerr=[[err[2]],[err[3]]], fmt='o', capsize=5,color=color)
plot_err(1,10,err=[1,1,1,1])

# plt.errorbar(x, y, xerr=[[1],[2]], fmt='o', capsize=5)
# plt.errorbar(x, y, xerr=[[2],[4]], fmt='o', capsize=5)

# plt.xlabel('X-axis label')
# plt.ylabel('Y-axis label')t
# plt.title('A chart of one data point with upper and lower error bars')
# plt.grid(True)

# Show plot
# plt.show()

print(
    f"plot -> ./test.png"
)
plt.savefig(f'./test.png')