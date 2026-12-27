"""Join the code image and a model.bin into a bootable ROM. usage: pack_rom.py code.bin model.bin out.gba TITLE"""
import os, sys
LOGO = bytes.fromhex(
    "24FFAE51699AA2213D84820A84E409AD11248B98C0817F21A352BE199309CE2010464A4AF82731EC58C7E83382E3CEBF85F4DF94CE4B09C194568AC0"
    "1372A7FC9F844D73A3CA9A615897A327FC039876231DC7610304AE56BF38840040A70EFDFF52FE036F9530F197FBC08560D68025A963BE03014E38E2"
    "F9A234FFBB3E0344780090CB88113A9465C07C6387F03CAFD625E48B380AAC7221D4F807")
MODEL_OFF = 0x40000
code, model = (open(p, "rb").read() for p in sys.argv[1:3])
assert len(code) <= MODEL_OFF, "code image overlaps the model"
assert model[:4] == b"GLM1", "not a model.bin"
rom = bytearray(code.ljust(MODEL_OFF, b"\xff") + model)
assert len(rom) <= 32 << 20, "over the 32 MB cartridge limit"
rom[4:0xA0] = LOGO
rom[0xA0:0xAC] = sys.argv[4].encode()[:12].ljust(12, b"\0")
rom[0xAC:0xB2] = b"CLME00"
rom[0xB2:0xBE] = b"\x96" + bytes(11)
rom[0xBD] = -(sum(rom[0xA0:0xBD]) + 0x19) & 255
rom[0xBE:0xC0] = b"\0\0"
tmp = sys.argv[3] + ".tmp"
open(tmp, "wb").write(rom)
os.replace(tmp, sys.argv[3])  # an emulator may have the old file mapped
print(f"{sys.argv[3]}: {len(rom)/1e6:.2f} MB, code {len(code)} bytes")
