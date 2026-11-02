"""One fixed color per lab, so the same lab has the same color on every plot."""
import pandas as pd
_ORDER = ["Baumstark", "GSE33147", "GSE35371", "GSE1121", "GSE7398", "GSE4556", "GSE15500", "GSE29486", "GSE29440", "GSE29439",
          "GSE21652", "GSE4562", "GSE12006", "GSE8706", "GSE3514", "ASAP-AffyData1"]
_PAL = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#7f7f7f",
        "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94"]
def lab_name(s): return pd.Series(s).astype(str).str.replace(r"Baumstark.*", "Baumstark", regex=True).values
def color(lab):
    return _PAL[_ORDER.index(lab)] if lab in _ORDER else "#b0b0b0"
