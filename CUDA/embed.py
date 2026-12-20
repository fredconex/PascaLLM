from pathlib import Path
root=Path(__file__).resolve().parent
lines=[]
for source in ('experts.cu','layers.cu','sparse.cu'):
    lines.extend((root/source).read_text().splitlines())
(root/'experts.inc').write_text('const ExpertSource: AnsiString =\n'+'+\n'.join("'"+s.replace("'","''")+"'#10" for s in lines)+';\n')
