"""Recreate Fig. 6 using the original archive without writing extracted files.

    python -B plate.py --archive /path/to/stitch.zip

Images and masks © Hyungjung Kim and Junhyeok Park (2026), StitchingNet-Seg
v5, https://doi.org/10.6084/m9.figshare.31222708.v5, licensed under CC BY 4.0
https://creativecommons.org/licenses/by/4.0/. Full RGB images are decoded and
resized for display. The masks are binarized. Labels and margins are added.
The archive and any image outputs must be kept separate from the code license.
"""
from argparse import ArgumentParser
from io import BytesIO
from zipfile import ZipFile
import hashlib
import numpy as np
from PIL import Image
from plot import page, panel, label, export, read, RED, NAVY, TEAL

def decode(archive, name, mode, digest):
    # Hash the decoded pixels and preserve the original channels for verification.
    with Image.open(BytesIO(archive.read(name))) as im:
        data = np.asarray(im.convert(mode))
    if data.shape[:2] != (224,224) or hashlib.sha256(data.tobytes()).hexdigest() != digest:
        raise ValueError(f'Unexpected decoded pixels in {name}. Check the archive and decoder.')
    return data

def signed(number):
    return f'{number:+.3f}'.replace('-', '−')

def plate(archive):
    data = read('cases')
    assert data.draw.eq(3).all() and len(data) == 4
    fig = page(3.88)
    for i, row in enumerate(data.itertuples(index=False)):
        x = .08 + 1.58*i
        rgb = decode(archive, row.file, 'RGB', row.image_sha256)
        raw = decode(archive, row.mask, 'L', row.mask_sha256)
        assert np.count_nonzero(raw) == row.mask_pixels
        assert set(np.unique(raw)) == {0, int(row.id.split('_')[1])}
        # No interpolation or overlays on masks. Vector outputs keep source pixels.
        for y, pixels in [(2.38, rgb), (.86, raw > 0)]:
            a = panel(fig,x,y,1.50,1.50)
            a.imshow(pixels, interpolation='none', cmap='gray', vmin=0, vmax=1)
            a.set_axis_off()
        # Recompute the signed distance to each allocation's own threshold.
        reserve = row.reserve_score - row.reserve_threshold
        reuse = row.reuse_score - row.reuse_threshold
        assert reserve > 0 and (reuse < 0) == (i in [0,2])
        label(fig, x+.75, .71, f'({"abcd"[i]})  {row.id}', NAVY, 9.2, True, 'center')
        label(fig, x+.75, .505, row.label, NAVY, 8.6, False, 'center')
        label(fig, x+.75, .302, 'Reserve  '+signed(reserve), NAVY, 8.5, False, 'center')
        label(fig, x+.75, .105, 'Exclusion  '+signed(reuse), RED if reuse<0 else TEAL,
              8.5, True, 'center')
    export(fig, 6)

if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--archive', required=True)
    with ZipFile(parser.parse_args().archive) as source:
        plate(source)
