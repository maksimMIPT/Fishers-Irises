import torch
from sklearn.datasets import load_iris

class mlp:
	def __init__(self):
		self.learning_rate = 0.8
		self.w1 = torch.randn(4, 24, requires_grad=True)
		self.b1 = torch.randn(24, requires_grad=True)
		self.w2 = torch.randn(24, 12, requires_grad=True)
		self.b2 = torch.randn(12, requires_grad=True)
		self.w3 = torch.randn(12, 6, requires_grad=True)
		self.b3 = torch.randn(6, requires_grad=True)
		self.w4 = torch.randn(6, 3, requires_grad=True)
		self.b4 = torch.randn(3, requires_grad=True)

	def forward(self, tx):
		z1 = torch.sigmoid(tx @ self.w1 + self.b1)
		z2 = torch.sigmoid(z1 @ self.w2 + self.b2)
		z3 = torch.sigmoid(z2 @ self.w3 + self.b3)
		z4 = torch.sigmoid(z3 @ self.w4 + self.b4)
		z4 = torch.softmax(z4, dim=1)
		return z4

	def sub_weights(self):
		with torch.no_grad():
			self.w1 -= self.learning_rate * self.w1.grad
			self.b1 -= self.learning_rate * self.b1.grad
			self.w2 -= self.learning_rate * self.w2.grad
			self.b2 -= self.learning_rate * self.b2.grad
			self.w3 -= self.learning_rate * self.w3.grad
			self.b3 -= self.learning_rate * self.b3.grad
			self.w4 -= self.learning_rate * self.w4.grad
			self.b4 -= self.learning_rate * self.b4.grad
		self.w1.grad.zero_()
		self.b1.grad.zero_()
		self.w2.grad.zero_()
		self.b2.grad.zero_()
		self.w3.grad.zero_()
		self.b3.grad.zero_()
		self.w4.grad.zero_()
		self.b4.grad.zero_()

def main():
	iris = load_iris()
	x = torch.tensor(iris["data"], dtype=torch.float32)
	y = torch.tensor(iris["target"])

	indexes = torch.randperm(len(x))
	x = x[indexes]
	y = y[indexes]

	train_size = int(len(x) * 0.8)
	x_train = x[:train_size]
	x_test = x[train_size:]
	y_train = y[:train_size]
	y_test = y[train_size:]

	cnt_epochs = 8000
	net = mlp()

	for _ in range(cnt_epochs):
		outputs = net.forward(x_train)
		loss = torch.nn.functional.cross_entropy(outputs, y_train)
		loss.backward()
		net.sub_weights();

	correct = 0
	total = len(x_test)
	with torch.no_grad():
		for i in range(total):
			output = net.forward(x_test[i].unsqueeze(0))
			predicted = torch.argmax(output)
			if predicted == y_test[i]:
				correct += 1
	accuracy = correct / total
	print(f"{accuracy * 100:.2f}%")

main()