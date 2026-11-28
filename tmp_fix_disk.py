import io
p = "analysis_update/pack_loop_sampling.py"
s = io.open(p, encoding="utf-8").read()
s = s.replace('disk = {"loop": "loop", "crn": "crn", "ind": "ind"}[mode]',
              'disk = {"loop": "loop", "crn": "crn", "replay": "replay"}[mode]')
io.open(p, "w", encoding="utf-8").write(s)
print("ok")
