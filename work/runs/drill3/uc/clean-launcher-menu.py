from pathlib import Path
import re
folders=['classic-launcher','classic-hogs-mumu2','classic-hogs-mumu3']
for folder in folders:
    root=Path(folder)
    f=root/'Hyper.cs'
    s=f.read_text(encoding='utf-8-sig')
    s=re.sub(r'(?<=string\[\] Models = ).*?;', '{ "mk-night", "drill3", "aq-trio", "bait-rl-16960" };',s,count=1)
    start=s.index('        Setting("1",')
    end=s.index('        Setting("D",',start)
    s=s[:start]+'''        Setting("1", "MK Bait", "Champion" + (selected == 0 ? "  ◀" : ""));
        Setting("2", "AQ Drill", "Champion" + (selected == 1 ? "  ◀" : ""));
        Setting("3", "AQ Piggies FB", "Trio Champion" + (selected == 2 ? "  ◀" : ""));
        Setting("4", "Log Bait", "League 16,960" + (selected == 3 ? "  ◀" : ""));
        Console.WriteLine();
'''+s[end:]
    s=re.sub(r'^\s*case "(?:h|b|n|l|v|a|s|e|y|u|i|o|z|k|j|drill)": choice = .*?; break;\n','\n',s,flags=re.M)
    s=s.replace('1–9 start model','1–4 start model').replace('ConsoleKey.F2 ? "drill"','ConsoleKey.F2 ? "2"')
    s=s.replace('                    if (index == 0) index = 10;\n','')
    f.write_text(s,encoding='utf-8-sig')
    f=root/'live.py'
    s=f.read_text(encoding='utf-8-sig')
    if "'mk-night':" not in s:
        s=s.replace("'aq-9856', 'aq-trio', 'drill3'", "'aq-9856', 'aq-trio', 'drill3', 'mk-night'")
        s=s.replace('                \'drill3\':','                \'mk-night\': (\'free-full-000040806.pt\', ROOT / \'work/runs/mk-night/live.pt\', \'MK Bait Champion\'),\n                \'drill3\':',1)
        s=s.replace('"aq-trio", "drill3","hogs-best"','"aq-trio", "drill3","mk-night","hogs-best"',1)
    compile(s,str(f),'exec')
    f.write_text(s,encoding='utf8')
