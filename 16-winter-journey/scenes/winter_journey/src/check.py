from motion import *
import textwrap
from pygments import lex
from pygments.lexers import CppLexer,PythonLexer
from pygments.token import Token
font=functools.lru_cache(None)(grid.font)
HERE=base
@functools.lru_cache(None)
def panel(name,marker):
    code=(HERE/name).read_text().splitlines()
    first=next(i for i,row in enumerate(code) if marker in row)
    img=Image.new('RGB',(1080,624),(8,10,14))
    d=ImageDraw.Draw(img)
    mono=font(22)
    step=mono.getlength("m")
    d.text((88,22),name,font=font(23),fill='#879ca8')
    y=73
    lexer=PythonLexer() if name.endswith('.py') else CppLexer()
    for number,line in enumerate(code[first:],first+1):
        d.text((75,y),str(number),anchor='ra',font=mono,fill='#536575')
        x=88
        for token,fragment in lex(line,lexer):
            if fragment=='\n': continue
            color=('#9fc5b6' if token in Token.Keyword else '#b5bdc8' if token in Token.Name else
                   '#d9ad87' if token in Token.Literal.Number else '#6f8d94' if token in Token.Comment else '#849eaf')
            for chunk in textwrap.wrap(fragment,width=60,drop_whitespace=False):
                if x+step*len(chunk)>958:
                    y+=32;x=140
                if y>595:return img
                d.text((round(x),y),chunk,font=mono,fill=color)
                x+=step*len(chunk)
        y+=32
        if y>595:break
    return img

def frame(t,field,convert=None):
    n=1 if t<122/24 else 2 if t<12 else 3
    raw=Image.fromarray(field.clip(0,255).astype('uint8'))
    photo=(convert or grid.ascii_frame)(raw)[0]
    img=Image.new('RGB',(1080,1920))
    img.paste(photo)
    d=ImageDraw.Draw(img,'RGBA')
    d.rounded_rectangle((75,115,555,179),radius=13,fill=(4,9,14,172))
    d.rounded_rectangle((801,115,1004,179),radius=13,fill=(4,9,14,172))
    d.text((96,148),f'72 km/h  0.5x  +{t*10:05.1f} m',font=font(25),anchor='lm',fill='#dfebf2')
    d.text((984,148),grid.HANDLE,font=font(25),anchor='rm',fill='#dfebf2')
    marker=('V track(' if t<2.5 else 'Frame vehicle(' if n==1 else 'void wheel(' if t<7.5 else 'void engine(' if t<10 else 'void camera(' if n==2 else 'float beam(' if t<14 else 'void flurry(' if t<16.5 else 'void coach(')
    img.paste(panel('train.cpp',marker),(0,1296))
    return img


import json
lib.project.argtypes=[ptr,ct.c_int]
lib.project.restype=None
