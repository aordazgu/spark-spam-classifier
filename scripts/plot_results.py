"""Draw the validation and holdout plots from the aggregate tables."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

mpl.rcParams.update({"font.size":11,"svg.fonttype":"none","svg.hashsalt":"csc369",
                     "axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.spines.bottom":False,
                     "text.color":"#182c3e","axes.labelcolor":"#182c3e",
                     "xtick.color":"#445669","ytick.color":"#445669"})
out = Path("images")
out.mkdir(exist_ok=True)


def read(name):
    with open("output/"+name+".csv") as f:
        return list(csv.DictReader(f))


def finish(fig, name):
    for suffix in ["svg","png"]:
        fig.savefig(out/(name+"."+suffix),dpi=155,bbox_inches="tight",pad_inches=.25,
                    metadata={"Date":None} if suffix == "svg" else {})
    plt.close(fig)


def draw():
    rows = read("validation")
    fig, ax = plt.subplots(figsize=(8.3,4.15))
    for method,label,marker,color,offset in [
            ("TF-IDF","TF-IDF","o","#007575",11),
            ("BoW","Word counts","s","#ae491b",-17)]:
        points = [(int(r["k"]),float(r["f1"])) for r in rows if r["model"] == method]
        ks, scores = zip(*points)
        ax.plot(ks,scores,lw=2,marker=marker,ms=7,color=color,label=label)
        for k,score in points:
            ax.annotate(f"{score:.4f}",(k,score),xytext=(0,offset),textcoords="offset points",
                        ha="center",color=color,fontsize=10)
    ax.set(xlabel="Neighbors (k)", ylabel="Spam F1", xticks=ks,
           xlim=(.4,9.6),ylim=(.765,.931),yticks=[.78,.81,.84,.87,.90])
    ax.set_title("Choosing k on 1,600 validation emails",loc="left",pad=12,weight="bold")
    ax.legend(loc="upper right",frameon=False,ncol=2)
    ax.grid(axis="y",color="#e1e7eb")
    ax.set_axisbelow(True)
    finish(fig,"validation")
    test = [r for r in read("test") if r["role"]!="fixed" and r["model"]!="Majority"]
    test.sort(key=lambda r:float(r["accuracy"]))
    fig, ax = plt.subplots(figsize=(8.1,4.3))
    for offset,key,title,color in [(0.17,"fp","Legitimate flagged","#a64517"),
                                    (-0.17,"fn","Spam missed","#116d81")]:
        bars=ax.barh([i+offset for i in range(len(test))],[int(r[key]) for r in test],
                     height=.29,label=title,color=color)
        ax.bar_label(bars,padding=5,fontsize=10)
    labels = [("Word counts" if r["model"]=="BoW" else r["model"]) +
              (" (k="+r["k"]+")" if r["k"] else "") for r in test]
    ax.set_yticks(range(len(test)),labels)
    ax.set(xlim=(0,168),ylim=(-.55,4.1),xlabel="Number of emails")
    ax.set_title("Errors on 843 legitimate emails and 757 spam emails",loc="left",pad=10,weight="bold")
    ax.legend(loc="upper left",ncol=2,frameon=False)
    ax.tick_params(axis="y",length=0,pad=9)
    ax.grid(axis="x",color="#e1e7eb")
    ax.set_axisbelow(True)
    finish(fig,"errors")


if __name__ == "__main__":
    draw()
