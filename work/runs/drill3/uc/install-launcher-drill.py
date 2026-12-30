from pathlib import Path
import re
for folder in map(Path, ['classic-launcher','classic-hogs-mumu2','classic-hogs-mumu3']):
    f=folder/'live.py'
    s=f.read_text(encoding='utf-8-sig')
    assert "'drill3':" not in s
    s=re.sub(r"""(['"])aq-trio\1(?=,\s*['"]hogs-best)""",r'\1aq-trio\1, \1drill3\1',s)
    line=next(line for line in s.splitlines() if "'aq-trio':" in line)
    s=s.replace(line,line+"\n                'drill3': ('free-full-000040806.pt', ROOT / 'work' / 'runs' / 'drill3' / 'live.pt', 'AQ Drill Champion'),")
    compile(s,str(f),'exec')
    f.write_text(s,encoding='utf-8')
    f=folder/'Hyper.cs'
    s=f.read_text(encoding='utf-8-sig')
    s=s.replace('"aq-9856" };','"aq-9856", "drill3" };')
    s=s.replace('        Setting("S",','        Setting("A", "AQ Drill", "Champion" + (Models[selected] == "drill3" ? "  ◀" : ""));\n        Setting("S",',1)
    s=s.replace('case "a": choice = "16"; break;','case "a": choice = Models.Length.ToString(); break;')
    # Keep the previous A shortcut for the 3,200 snapshot available via model cycling.
    assert 'case "a": choice = Models.Length.ToString();' in s
    f.write_text(s,encoding='utf-8-sig')
