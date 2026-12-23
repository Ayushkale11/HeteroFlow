from pathlib import Path
import cv2,hashlib,json
root=Path.cwd()
out=root/"build/image-calibration"
out.mkdir(exist_ok=True)
paths=sorted((root/"build/highres/nasa-native").glob("*.png"))[:10]
assert len(paths)==10
manifest=[]
for group,w,h in (("small",320,240),("medium",1920,1080),("large",3840,2160)):
 (out/group).mkdir(exist_ok=True)
 for i,path in enumerate(paths):
  image=cv2.imread(str(path)); assert image is not None
  image=cv2.resize(image,(w,h),interpolation=cv2.INTER_AREA)
  dest=out/group/f"{i:02}.png"
  assert cv2.imwrite(str(dest),image)
  manifest.append(dict(group=group,source=str(path.relative_to(root)),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
(root/"research/image-calibration/inputs.json").write_text(json.dumps(manifest,indent=2))
