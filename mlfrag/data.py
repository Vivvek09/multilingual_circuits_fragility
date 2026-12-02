"""Matched multilingual concepts and prompt construction.

Three tasks share one concept table so that every language sees *the same meanings*:

* ``translate``  Wendler-style few-shot word translation  ``Français: fleur - 中文: 花``  (src -> tgt, all
                 ordered language pairs, so the input language and the output language vary independently)
* ``antonym``    monolingual few-shot antonyms in language L   (semantic operation, output in L)
* ``repeat``     ``中文: 花 - 中文: 花``  copy control: same answer tokens, (almost) no semantic computation

Answers are single words; scoring uses the *first answer token* (with alternates, see ``variants_of``).

Provenance / review status (be honest in the write-up): the table was drafted by hand with an AI assistant
from basic vocabulary. en/fr/de/es are high-confidence; ru/hi/zh/ja entries are common dictionary forms but
have NOT been checked by native speakers yet. ``REVIEW`` lists entries we already consider ambiguous; the
analysis can drop them with ``drop_flagged=True``. A native-speaker pass over a 50-concept sample is the
first data-quality task before any submission.
"""
from __future__ import annotations

import random
import unicodedata

LANGS = ["en", "fr", "de", "es", "ru", "hi", "zh", "ja"]
LANG_NAME = {"en": "English", "fr": "Français", "de": "Deutsch", "es": "Español", "ru": "Русский",
             "hi": "हिन्दी", "zh": "中文", "ja": "日本語"}
SCRIPT = {"en": "Latin", "fr": "Latin", "de": "Latin", "es": "Latin", "ru": "Cyrillic", "hi": "Devanagari",
          "zh": "Han", "ja": "Japanese"}

# one row per concept: en | fr | de | es | ru | hi | zh | ja ; alternates separated by "/"
_NOUNS = """
water|eau|Wasser|agua|вода|पानी|水|水
fire|feu|Feuer|fuego|огонь|आग|火|火
sun|soleil|Sonne|sol|солнце|सूरज|太阳|太陽
moon|lune|Mond|luna|луна|चाँद/चांद|月亮|月
star|étoile|Stern|estrella|звезда|तारा|星星|星
tree|arbre|Baum|árbol|дерево|पेड़|树|木
flower|fleur|Blume|flor|цветок|फूल|花|花
dog|chien|Hund|perro|собака|कुत्ता|狗|犬
cat|chat|Katze|gato|кошка|बिल्ली|猫|猫
bird|oiseau|Vogel|pájaro|птица|पक्षी/चिड़िया|鸟|鳥
fish|poisson|Fisch|pez|рыба|मछली|鱼|魚
horse|cheval|Pferd|caballo|лошадь|घोड़ा|马|馬
cow|vache|Kuh|vaca|корова|गाय|牛|牛
house|maison|Haus|casa|дом|घर|房子|家
book|livre|Buch|libro|книга|किताब/पुस्तक|书|本
door|porte|Tür|puerta|дверь|दरवाज़ा|门|ドア
window|fenêtre|Fenster|ventana|окно|खिड़की|窗户|窓
table|table|Tisch|mesa|стол|मेज़|桌子|テーブル
chair|chaise|Stuhl|silla|стул|कुर्सी|椅子|椅子
bread|pain|Brot|pan|хлеб|रोटी|面包|パン
milk|lait|Milch|leche|молоко|दूध|牛奶|牛乳
apple|pomme|Apfel|manzana|яблоко|सेब|苹果|りんご/リンゴ/林檎
egg|œuf|Ei|huevo|яйцо|अंडा|鸡蛋|卵
salt|sel|Salz|sal|соль|नमक|盐|塩
sugar|sucre|Zucker|azúcar|сахар|चीनी/शक्कर|糖|砂糖
rice|riz|Reis|arroz|рис|चावल|米/大米|米
tea|thé|Tee|té|чай|चाय|茶|茶/お茶
city|ville|Stadt|ciudad|город|शहर|城市|都市/町
river|rivière/fleuve|Fluss|río|река|नदी|河|川
mountain|montagne|Berg|montaña|гора|पहाड़|山|山
sea|mer|Meer|mar|море|समुद्र|海|海
rain|pluie|Regen|lluvia|дождь|बारिश|雨|雨
snow|neige|Schnee|nieve|снег|बर्फ़|雪|雪
wind|vent|Wind|viento|ветер|हवा|风|風
cloud|nuage|Wolke|nube|облако|बादल|云|雲
sky|ciel|Himmel|cielo|небо|आसमान/आकाश|天空|空
stone|pierre|Stein|piedra|камень|पत्थर|石头|石
gold|or|Gold|oro|золото|सोना|金|金
iron|fer|Eisen|hierro|железо|लोहा|铁|鉄
money|argent|Geld|dinero|деньги|पैसा|钱|お金/金
king|roi|König|rey|король|राजा|国王|王
mother|mère|Mutter|madre|мать/мама|माँ/माता|母亲/妈妈|母
father|père|Vater|padre|отец|पिता|父亲/爸爸|父
child|enfant|Kind|niño|ребёнок|बच्चा|孩子|子供
man|homme|Mann|hombre|мужчина|आदमी|男人|男
woman|femme|Frau|mujer|женщина|औरत/महिला|女人|女
friend|ami|Freund|amigo|друг|दोस्त|朋友|友達
teacher|professeur|Lehrer|maestro/profesor|учитель|शिक्षक|老师|先生
doctor|médecin|Arzt|médico|врач|डॉक्टर|医生|医者
school|école|Schule|escuela|школа|स्कूल|学校|学校
car|voiture|Auto|coche|машина|गाड़ी/कार|汽车|車
train|train|Zug|tren|поезд|रेलगाड़ी/ट्रेन|火车|電車
ship|bateau|Schiff|barco|корабль|जहाज़|船|船
road|route|Straße|camino|дорога|सड़क|路|道
hand|main|Hand|mano|рука|हाथ|手|手
foot|pied|Fuß|pie|нога|पैर|脚|足
eye|œil|Auge|ojo|глаз|आँख|眼睛|目
ear|oreille|Ohr|oreja|ухо|कान|耳朵|耳
head|tête|Kopf|cabeza|голова|सिर|头|頭
heart|cœur|Herz|corazón|сердце|दिल|心|心
blood|sang|Blut|sangre|кровь|खून|血|血
mouth|bouche|Mund|boca|рот|मुँह|嘴|口
tooth|dent|Zahn|diente|зуб|दाँत|牙齿|歯
hair|cheveux|Haar|pelo|волосы|बाल|头发|髪
night|nuit|Nacht|noche|ночь|रात|夜晚/夜|夜
year|année|Jahr|año|год|साल/वर्ष|年|年
time|temps|Zeit|tiempo|время|समय|时间|時間
word|mot|Wort|palabra|слово|शब्द|词|言葉
name|nom|Name|nombre|имя|नाम|名字|名前
song|chanson|Lied|canción|песня|गाना/गीत|歌|歌
game|jeu|Spiel|juego|игра|खेल|游戏|ゲーム
war|guerre|Krieg|guerra|война|युद्ध|战争|戦争
love|amour|Liebe|amor|любовь|प्यार/प्रेम|爱|愛
country|pays|Land|país|страна|देश|国家|国
language|langue|Sprache|idioma/lengua|язык|भाषा|语言|言語
color|couleur|Farbe|color|цвет|रंग|颜色|色
garden|jardin|Garten|jardín|сад|बगीचा|花园|庭
village|village|Dorf|pueblo|деревня|गाँव|村庄|村
island|île|Insel|isla|остров|द्वीप|岛|島
forest|forêt|Wald|bosque|лес|जंगल|森林|森
lake|lac|See|lago|озеро|झील|湖|湖
bear|ours|Bär|oso|медведь|भालू|熊|熊
lion|lion|Löwe|león|лев|शेर|狮子|ライオン
mouse|souris|Maus|ratón|мышь|चूहा|老鼠|ネズミ
snake|serpent|Schlange|serpiente|змея|साँप|蛇|蛇
pig|cochon|Schwein|cerdo|свинья|सूअर|猪|豚
chicken|poulet|Huhn|pollo|курица|मुर्गी|鸡|鶏
sheep|mouton|Schaf|oveja|овца|भेड़|羊|羊
key|clé|Schlüssel|llave|ключ|चाबी|钥匙|鍵
knife|couteau|Messer|cuchillo|нож|चाकू|刀|ナイフ
bed|lit|Bett|cama|кровать|बिस्तर|床|ベッド
clock|horloge|Uhr|reloj|часы|घड़ी|钟|時計
letter|lettre|Brief|carta|письмо|पत्र/चिट्ठी|信|手紙
paper|papier|Papier|papel|бумага|कागज़|纸|紙
bridge|pont|Brücke|puente|мост|पुल|桥|橋
church|église|Kirche|iglesia|церковь|गिरजाघर|教堂|教会
shoe|chaussure|Schuh|zapato|ботинок|जूता|鞋|靴
shirt|chemise|Hemd|camisa|рубашка|कमीज़|衬衫|シャツ
oil|huile|Öl|aceite|масло|तेल|油|油
wine|vin|Wein|vino|вино|शराब|葡萄酒|ワイン
meat|viande|Fleisch|carne|мясо|मांस|肉|肉
soup|soupe|Suppe|sopa|суп|सूप|汤|スープ
honey|miel|Honig|miel|мёд|शहद|蜂蜜|蜂蜜
butterfly|papillon|Schmetterling|mariposa|бабочка|तितली|蝴蝶|蝶
spider|araignée|Spinne|araña|паук|मकड़ी|蜘蛛|蜘蛛/クモ
leaf|feuille|Blatt|hoja|лист|पत्ता|叶子|葉
grass|herbe|Gras|hierba|трава|घास|草|草
seed|graine|Samen|semilla|семя|बीज|种子|種
summer|été|Sommer|verano|лето|गर्मी|夏天|夏
winter|hiver|Winter|invierno|зима|सर्दी|冬天|冬
morning|matin|Morgen|mañana|утро|सुबह|早上|朝
week|semaine|Woche|semana|неделя|हफ़्ता/सप्ताह|星期|週
music|musique|Musik|música|музыка|संगीत|音乐|音楽
picture|image|Bild|imagen|картина|तस्वीर|图片|絵
dream|rêve|Traum|sueño|сон|सपना|梦|夢
death|mort|Tod|muerte|смерть|मौत/मृत्यु|死亡|死
life|vie|Leben|vida|жизнь|जीवन|生命|命/人生
truth|vérité|Wahrheit|verdad|правда|सच/सत्य|真相|真実
peace|paix|Frieden|paz|мир|शांति|和平|平和
work|travail|Arbeit|trabajo|работа|काम|工作|仕事
voice|voix|Stimme|voz|голос|आवाज़|声音|声
smoke|fumée|Rauch|humo|дым|धुआँ|烟|煙
glass|verre|Glas|vaso|стакан|गिलास|杯子|コップ
box|boîte|Kiste|caja|коробка|डिब्बा|盒子|箱
ring|anneau/bague|Ring|anillo|кольцо|अंगूठी|戒指|指輪
cheese|fromage|Käse|queso|сыр|पनीर|奶酪|チーズ
fruit|fruit|Obst|fruta|фрукт|फल|水果|果物
onion|oignon|Zwiebel|cebolla|лук|प्याज़|洋葱|玉ねぎ
bone|os|Knochen|hueso|кость|हड्डी|骨头|骨
skin|peau|Haut|piel|кожа|त्वचा|皮肤|肌
wall|mur|Wand|pared|стена|दीवार|墙|壁
roof|toit|Dach|techo|крыша|छत|屋顶|屋根
kitchen|cuisine|Küche|cocina|кухня|रसोई|厨房|台所
hospital|hôpital|Krankenhaus|hospital|больница|अस्पताल|医院|病院
market|marché|Markt|mercado|рынок|बाज़ार|市场|市場
army|armée|Armee|ejército|армия|सेना|军队|軍隊
god|dieu|Gott|dios|бог|भगवान|神|神
"""

# antonym pairs: (word, antonym) per language; used in both directions
_ANTONYMS = """
hot,cold|chaud,froid|heiß,kalt|caliente,frío|горячий,холодный|गर्म,ठंडा|热,冷|熱い,冷たい
big,small|grand,petit|groß,klein|grande,pequeño|большой,маленький|बड़ा,छोटा|大,小|大きい,小さい
good,bad|bon,mauvais|gut,schlecht|bueno,malo|хороший,плохой|अच्छा,बुरा|好,坏|良い,悪い
high,low|haut,bas|hoch,niedrig|alto,bajo|высокий,низкий|ऊँचा,नीचा|高,低|高い,低い
fast,slow|rapide,lent|schnell,langsam|rápido,lento|быстрый,медленный|तेज़,धीमा|快,慢|速い,遅い
old,new|vieux,nouveau|alt,neu|viejo,nuevo|старый,новый|पुराना,नया|旧,新|古い,新しい
rich,poor|riche,pauvre|reich,arm|rico,pobre|богатый,бедный|अमीर,गरीब|富,穷|豊か,貧しい
happy,sad|heureux,triste|glücklich,traurig|feliz,triste|счастливый,грустный|खुश,दुखी|快乐,悲伤|嬉しい,悲しい
strong,weak|fort,faible|stark,schwach|fuerte,débil|сильный,слабый|मज़बूत,कमज़ोर|强,弱|強い,弱い
heavy,light|lourd,léger|schwer,leicht|pesado,ligero|тяжёлый,лёгкий|भारी,हल्का|重,轻|重い,軽い
open,closed|ouvert,fermé|offen,geschlossen|abierto,cerrado|открытый,закрытый|खुला,बंद|开,关|開いた,閉じた
full,empty|plein,vide|voll,leer|lleno,vacío|полный,пустой|भरा,खाली|满,空|いっぱい,空っぽ
clean,dirty|propre,sale|sauber,schmutzig|limpio,sucio|чистый,грязный|साफ़,गंदा|干净,脏|きれい,汚い
easy,difficult|facile,difficile|einfach,schwierig|fácil,difícil|лёгкий,трудный|आसान,मुश्किल|简单,困难|易しい,難しい
wet,dry|mouillé,sec|nass,trocken|mojado,seco|мокрый,сухой|गीला,सूखा|湿,干|濡れた,乾いた
thick,thin|épais,mince|dick,dünn|grueso,delgado|толстый,тонкий|मोटा,पतला|厚,薄|厚い,薄い
wide,narrow|large,étroit|breit,schmal|ancho,estrecho|широкий,узкий|चौड़ा,संकरा|宽,窄|広い,狭い
near,far|proche,lointain|nah,fern|cercano,lejano|близкий,далёкий|पास,दूर|近,远|近い,遠い
true,false|vrai,faux|wahr,falsch|verdadero,falso|истинный,ложный|सच,झूठ|真,假|本当,嘘
alive,dead|vivant,mort|lebendig,tot|vivo,muerto|живой,мёртвый|ज़िंदा,मुर्दा|活,死|生きている,死んだ
hard,soft|dur,mou|hart,weich|duro,blando|твёрдый,мягкий|सख़्त,नरम|硬,软|硬い,柔らかい
sweet,bitter|sucré,amer|süß,bitter|dulce,amargo|сладкий,горький|मीठा,कड़वा|甜,苦|甘い,苦い
beautiful,ugly|beau,laid|schön,hässlich|hermoso,feo|красивый,уродливый|सुंदर,बदसूरत|美,丑|美しい,醜い
right,left|droite,gauche|rechts,links|derecha,izquierda|правый,левый|दायाँ,बायाँ|右,左|右,左
black,white|noir,blanc|schwarz,weiß|negro,blanco|чёрный,белый|काला,सफ़ेद|黑,白|黒い,白い
day,night|jour,nuit|Tag,Nacht|día,noche|день,ночь|दिन,रात|白天,黑夜|昼,夜
first,last|premier,dernier|erste,letzte|primero,último|первый,последний|पहला,आख़िरी|第一,最后|最初,最後
safe,dangerous|sûr,dangereux|sicher,gefährlich|seguro,peligroso|безопасный,опасный|सुरक्षित,ख़तरनाक|安全,危险|安全,危険
love,hate|amour,haine|Liebe,Hass|amor,odio|любовь,ненависть|प्यार,नफ़रत|爱,恨|愛,憎しみ
win,lose|gagner,perdre|gewinnen,verlieren|ganar,perder|выиграть,проиграть|जीतना,हारना|赢,输|勝つ,負ける
buy,sell|acheter,vendre|kaufen,verkaufen|comprar,vender|покупать,продавать|ख़रीदना,बेचना|买,卖|買う,売る
come,go|venir,aller|kommen,gehen|venir,ir|приходить,уходить|आना,जाना|来,去|来る,行く
question,answer|question,réponse|Frage,Antwort|pregunta,respuesta|вопрос,ответ|सवाल,जवाब|问题,答案|質問,答え
friend,enemy|ami,ennemi|Freund,Feind|amigo,enemigo|друг,враг|दोस्त,दुश्मन|朋友,敌人|友達,敵
beginning,end|début,fin|Anfang,Ende|principio,fin|начало,конец|शुरुआत,अंत|开始,结束|始まり,終わり
summer,winter|été,hiver|Sommer,Winter|verano,invierno|лето,зима|गर्मी,सर्दी|夏天,冬天|夏,冬
north,south|nord,sud|Norden,Süden|norte,sur|север,юг|उत्तर,दक्षिण|北,南|北,南
east,west|est,ouest|Osten,Westen|este,oeste|восток,запад|पूर्व,पश्चिम|东,西|東,西
boy,girl|garçon,fille|Junge,Mädchen|niño,niña|мальчик,девочка|लड़का,लड़की|男孩,女孩|男の子,女の子
inside,outside|dedans,dehors|innen,außen|dentro,fuera|внутри,снаружи|अंदर,बाहर|内,外|内,外
"""

# entries we already consider ambiguous / sense-mismatched: (concept_en, lang)
REVIEW = {("table", "ja"), ("money", "ja"), ("night", "zh"), ("heart", "zh"), ("rich", "zh"), ("full", "ja"),
          ("alive", "ja"), ("wet", "zh"), ("ring", "fr"), ("box", "de"), ("glass", "es"), ("life", "ja"),
          ("easy", "ru"), ("near", "fr"), ("true", "ja"), ("old", "zh"), ("wide", "fr")}


def _parse_nouns():
    out = []
    for line in _NOUNS.strip().splitlines():
        cells = line.split("|")
        assert len(cells) == len(LANGS), line
        out.append({lang: cell.split("/") for lang, cell in zip(LANGS, cells)})
    return out


def _parse_antonyms():
    out = []
    for line in _ANTONYMS.strip().splitlines():
        cells = line.split("|")
        assert len(cells) == len(LANGS), line
        out.append({lang: tuple(cell.split(",")) for lang, cell in zip(LANGS, cells)})
    return out


NOUNS = _parse_nouns()
ANTONYMS = _parse_antonyms()


def variants_of(word: str, lang: str) -> list[str]:
    """Orthographic alternates that should also count as correct (first-token scoring)."""
    w = unicodedata.normalize("NFC", word)
    out = [w]
    if lang == "ru" and "ё" in w:
        out.append(w.replace("ё", "е"))
    if lang == "hi":
        d = unicodedata.normalize("NFD", w)
        no_nukta = unicodedata.normalize("NFC", d.replace("़", ""))
        if no_nukta != w:
            out.append(no_nukta)
        # candrabindu <-> anusvara spelling variation (चाँद / चांद)
        if "ँ" in w:
            out.append(w.replace("ँ", "ं"))
    if lang in ("en", "fr", "es"):
        out.append(w[:1].upper() + w[1:])
    if lang == "de":
        out.append(w.lower())
    seen, uniq = set(), []
    for x in out:
        if x not in seen:
            seen.add(x)
            uniq.append(x)
    return uniq


def _fmt_pair(src_lang, src_word, tgt_lang, tgt_word=None, template=0):
    if template == 0:
        s = f"{LANG_NAME[src_lang]}: {src_word} - {LANG_NAME[tgt_lang]}:"
    else:
        s = f"{LANG_NAME[src_lang]}: {src_word}\n{LANG_NAME[tgt_lang]}:"
    return s if tgt_word is None else f"{s} {tgt_word}"


_SEP = {0: "\n", 1: "\n\n"}
_ANT = {0: "{} -> {}", 1: "{} ↔ {}"}


def build_prompts(langs: list[str], tasks: list[str], n_per_pair: int | None = None, n_shots: int = 4,
                  seed: int = 0, drop_flagged: bool = False, templates=(0,)) -> list[dict]:
    """Returns a list of items. Each item has ``prompt`` (text up to and including the final colon/arrow; the
    answer follows after a single space), ``answers`` (alternate spellings), ``answer_en`` (the English
    word for the same meaning, used for the English-pivot readout), ``concept``, ``task``, ``src``, ``tgt``.
    """
    items = []
    for template in templates:
        items += _build(langs, tasks, n_per_pair, n_shots, seed, drop_flagged, template)
    for i, it in enumerate(items):
        it["id"] = f"{it['task']}-{it['src']}-{it['tgt']}-t{it['template']}-{i:05d}"
    return items


def _build(langs, tasks, n_per_pair, n_shots, seed, drop_flagged, template):
    rng = random.Random(seed)   # same concept sample and demos for every template
    items = []
    sep = _SEP[template]

    def flagged(concept, lang):
        return drop_flagged and (concept, lang) in REVIEW

    if "translate" in tasks or "repeat" in tasks:
        nouns = NOUNS
        for task in [t for t in ("translate", "repeat") if t in tasks]:
            pairs = [(s, t) for s in langs for t in langs if (s != t) == (task == "translate")]
            # one concept sample shared by every pair, so language comparisons stay paired by concept
            idx = list(range(len(nouns)))
            rng.shuffle(idx)
            if n_per_pair:
                idx = idx[: n_per_pair]
            for s, t in pairs:
                for ci in idx:
                    row = nouns[ci]
                    concept = row["en"][0]
                    if flagged(concept, t) or flagged(concept, s):
                        continue
                    demo_ids = [j for j in rng.sample(range(len(nouns)), n_shots + 1) if j != ci][:n_shots]
                    demos = [_fmt_pair(s, nouns[j][s][0], t, nouns[j][t][0], template) for j in demo_ids]
                    prompt = sep.join(demos + [_fmt_pair(s, row[s][0], t, None, template)])
                    answers = [v for a in row[t] for v in variants_of(a, t)]
                    items.append(dict(task=task, src=s, tgt=t, concept=concept, prompt=prompt, answers=answers,
                                      answer_en=row["en"][0], src_word=row[s][0],
                                      review=(concept, t) in REVIEW, template=template))
    if "antonym" in tasks:
        for lang in langs:
            for ai, row in enumerate(ANTONYMS):
                for direction in (0, 1):
                    w, a = row[lang] if direction == 0 else row[lang][::-1]
                    en_w, en_a = row["en"] if direction == 0 else row["en"][::-1]
                    concept = f"{en_w}->{en_a}"
                    if flagged(row["en"][0], lang):
                        continue
                    demo_ids = [j for j in rng.sample(range(len(ANTONYMS)), n_shots + 1) if j != ai][:n_shots]
                    demos = [_ANT[template].format(*ANTONYMS[j][lang]) for j in demo_ids]
                    prompt = sep.join(demos + [_ANT[template].format(w, "").rstrip()])
                    items.append(dict(task="antonym", src=lang, tgt=lang, concept=concept, prompt=prompt,
                                      answers=variants_of(a, lang), answer_en=en_a, src_word=w,
                                      review=(row["en"][0], lang) in REVIEW, template=template))
    return items
