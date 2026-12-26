import re, sys
import matplotlib.pyplot as plt

LOG_FREQ = 200  # same as --log_freq
for path in sys.argv[1:]:
    loss = [float(x) for x in re.findall(r"\bloss:([0-9.]+)", open(path, errors="ignore").read())]
    steps = [LOG_FREQ * (i + 1) for i in range(len(loss))]
    plt.plot(steps, loss, label=path.removesuffix(".log"))

plt.xlabel("Training step")
plt.ylabel("Loss")
plt.yscale("log")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=200)
