from pathlib import Path
for name in ('classic-launcher','classic-hogs-mumu2','classic-hogs-mumu3'):
    root=Path(name)
    f=root/'Hyper.cs'
    s=f.read_text(encoding='utf-8-sig').replace('Setting("A", "AQ Drill"', 'Setting("F2", "AQ Drill"')
    s=s.replace('case "a": choice = Models.Length.ToString(); break;', 'case "a": choice = "16"; break;\n                    case "drill": choice = Models.Length.ToString(); break;')
    s=s.replace('choice = key.Key == ConsoleKey.Enter ? "" : key.KeyChar.ToString();','choice = key.Key == ConsoleKey.F2 ? "drill" : key.Key == ConsoleKey.Enter ? "" : key.KeyChar.ToString();')
    f.write_text(s,encoding='utf-8-sig')
    f=root/'live.py'
    s=f.read_text(encoding='utf8').replace('warning = specialist_warning(answer["deck"])','''if full_checkpoint == "drill3":
                    expected = set("giant-snowball-ev1 archer-queen cannon-ev1 skeletons fireball goblin-drill knight electro-spirit".split())
                    missing = sorted(expected.difference(answer["deck"]))
                    warning = "AQ Drill deck mismatch. Missing " + ", ".join(missing) if missing else None
                else:
                    warning = specialist_warning(answer["deck"])''')
    compile(s,str(f),'exec')
    f.write_text(s,encoding='utf8')
