"""Create a review-only SHA256 list of original train-derived local artifacts.
Does not copy artifacts, disclose absolute paths, or inspect P2. Review before publishing.
"""
import argparse,json
from pathlib import Path
from p2_delivery import inventory,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--candidate',choices=('v16','snapshot'),default='v16')
    p.add_argument('--output',type=Path,default=Path('artifact_inventory_review.json'))
    a=p.parse_args()
    if a.output.exists():raise ValueError('Choose a new output; no overwrite')
    files=[]
    for name in inventory(a.candidate):
        f=Path(name)
        item=dict(relative_path=name,present=f.is_file(),redistribution='review required')
        if f.is_file():
            item.update(bytes=f.stat().st_size,sha256=sha(f))
        files.append(item)
    a.output.write_text(json.dumps(dict(candidate=a.candidate,note='Review before publication; fingerprints only, no files copied. Missing entries indicate incomplete replay inputs.',files=files),indent=2),encoding='utf-8')
    print('Review inventory saved:',a.output)
if __name__=='__main__':main()
