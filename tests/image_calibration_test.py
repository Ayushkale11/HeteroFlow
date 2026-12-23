import csv,subprocess,sys,tempfile
from pathlib import Path
app=sys.argv[1]
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);dest=root/"profile.csv"
 def call():return subprocess.run([app,"--calibrate-images",str(root),str(dest)],capture_output=True,text=True)
 assert call().returncode!=0 and not dest.exists()
 for group,w,h in (("small",320,240),("medium",1920,1080),("large",3840,2160)):
  (root/group).mkdir()
  (root/group/"photo.ppm").write_bytes(f"P6\n{w} {h}\n255\n".encode()+bytes([50,100,150])*(w*h))
 result=call();assert result.returncode==0,result.stderr
 rows=list(csv.DictReader(dest.open()));assert len(rows) in (9,18)
 assert all(float(r["median_total_ms"])>0 and r["trials"]=="10" for r in rows)
 before=dest.read_bytes()
 (root/"large/photo.ppm").write_bytes(b"P6\n1 1\n255\nabc")
 assert call().returncode!=0 and dest.read_bytes()==before
print("image calibration CLI verified")
