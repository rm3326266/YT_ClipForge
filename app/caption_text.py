"""Readable Roman Hindi fallback for legacy/general ASR; Apex is preferred for new Hinglish audio."""
import re, unicodedata
_CONS=dict(zip('कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह','k kh g gh ng ch chh j jh ny t th d dh n t th d dh n p ph b bh m y r l v sh sh s h'.split()))
_VOW=dict(zip('अआइईउऊऋएऐओऔ','a aa i ee u oo ri e ai o au'.split()))
_MARK=dict(zip('ािीुूृेैोौ','aa i ee u oo ri e ai o au'.split()))
_SPECIAL={'क़':'q','ख़':'kh','ग़':'gh','ज़':'z','ड़':'d','ढ़':'dh','फ़':'f','य़':'y'}
_COMMON={'है':'hai','हैं':'hain','मैं':'main','में':'mein','नहीं':'nahi','क्या':'kya','क्यों':'kyun','और':'aur','यह':'yeh','वह':'woh','आप':'aap','तुम':'tum','हम':'hum','था':'tha','थे':'the','थी':'thi','भी':'bhi','तो':'toh','को':'ko','का':'ka','की':'ki','के':'ke','से':'se','कर':'kar','रहा':'raha','रहे':'rahe','रही':'rahi','गया':'gaya','गई':'gayi','अच्छा':'achha','बहुत':'bahut','हूँ':'hoon','हूं':'hoon','दोस्त':'dost','मतलब':'matlab','हुआ':'hua','आज':'aaj','कल':'kal','बात':'baat','मेरे':'mere','मुझे':'mujhe','तुम्हें':'tumhe','लोग':'log','लोगों':'logon','सही':'sahi','सीन':'scene','मीटिंग':'meeting','वीडियो':'video','पॉडकास्ट':'podcast','कॉलेज':'college','इंग्लिश':'English','हिंदी':'Hindi','हिन्दी':'Hindi','ओके':'okay','यार':'yaar','चलो':'chalo','लेकिन':'lekin','कहानी':'kahani','करना':'karna','करते':'karte'}

def _dev(word):
    word=unicodedata.normalize('NFD',word)
    if word in _COMMON:return _COMMON[word]
    out=[];i=0;implicit=False
    while i<len(word):
        ch=word[i]; pair=word[i:i+2]
        if pair in _SPECIAL or ch in _CONS:
            out.append(_SPECIAL[pair] if pair in _SPECIAL else _CONS[ch]);i+=2 if pair in _SPECIAL else 1
            if i<len(word) and word[i]=='्': i+=1;implicit=False
            elif i<len(word) and word[i] in _MARK:out.append(_MARK[word[i]]);i+=1;implicit=False
            else:out.append('a');implicit=True
            continue
        implicit=False
        if ch in _VOW:out.append(_VOW[ch])
        elif ch in ('ं','ँ'):out.append('n')
        elif ch=='ः':out.append('h')
        elif ch in '०१२३४५६७८९':out.append(str('०१२३४५६७८९'.index(ch)))
        elif ch in '।॥':out.append('.')
        i+=1
    if implicit and len(out)>2:out.pop()
    return ''.join(out)

def roman_text(text):
    text=re.sub(r'[\u0900-\u0963\u0966-\u097f]+',lambda m:_dev(m.group()),str(text))
    # Preserve ASCII English, punctuation, digits; fold accented Latin letters.
    text=unicodedata.normalize('NFKD',text.replace('।','.').replace('॥','.')).translate(str.maketrans({'’':"'",'‘':"'",'“':'"','”':'"','–':'-','—':'-','…':'...'}))
    return re.sub(r'\s+',' ',''.join(c for c in text if c.isascii() and (c.isprintable() or c.isspace()))).strip()
