"""Genre prototypes for the existing Russian text and poster encoders."""
import re
import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoModel, AutoTokenizer

from common import CACHE, ROOT, read_data
from encode import GENRES, batch_text

# Genre | indicative plot fragments | poster concept | distinctive word stems.
# These are hand-written genre descriptions, not film-specific annotations.
CUES = """биография|История жизни знаменитого человека. Биографическая картина основана на реальных событиях.|Рассказ о детстве, судьбе, творчестве и личной жизни выдающегося деятеля, его пути к славе.|a true story biopic with a portrait of a famous historical figure|биограф документальн-биограф жизнеописан
боевик|Герой противостоит бандитам и террористам, спасая заложников. Погони, взрывы и перестрелки.|Боец сражается с врагами и мстит за смерть близких. Спецагент отправляется на опасное задание.|an action hero with guns, martial arts, explosions and fast cars|боевик спецназ перестрелк единоборств
вестерн|На Диком Западе шериф и ковбой вступают в перестрелку с бандой грабителей.|Индейцы, переселенцы, охотники за головами, лошади и ранчо на американской границе.|cowboys in hats on horseback with revolvers in the wild west|вестерн ковбо ранчо шериф
военный|Идёт Вторая мировая война. Солдаты и офицеры на фронте, партизаны на оккупированной территории.|Воинская часть под командованием капитана участвует в сражении против вражеской армии.|uniformed soldiers, battlefield, tanks and fighter planes|войн военн фронт фашист нацист полка солдат оккупац
детектив|Детектив расследует загадочное убийство. Кто убийца и какой у него мотив? Улики ведут к неожиданной разгадке.|После таинственного исчезновения следователь и частный сыщик пытаются выяснить правду, подозревая каждого.|a mysterious detective investigating a murder, clues and suspects|детектив сыщик расследова разгадк улик
документальный|Документальный фильм рассказывает о реальных событиях. Архивные кадры, интервью, хроника и свидетельства очевидцев.|Камера наблюдает за жизнью людей и природой. В фильме собраны записи выступлений и воспоминания современников.|a documentary with archival photographs, real footage and interviews|документал интервью кинохроник хроник
драма|Трагическая история жизни обычных людей. Семейный конфликт и трудный нравственный выбор приводят к потере близких.|Человек пытается пережить одиночество, справиться с горем, найти смысл жизни и наладить отношения с семьей.|serious emotional faces, troubled family, tragic and realistic human drama|драматическ драма трагическ
история|Исторические события прошлых веков. Короли, императоры, дворцовые интриги и борьба за престол.|Экранизация реального исторического события, изменившего судьбу страны. Революция и политическая борьба.|historical epic with authentic period costumes, kings and ancient battles|историческ престол монарх император средневек
комедия|Смешная история о неудачнике. Нелепое недоразумение порождает целую череду забавных ситуаций.|Герои пытаются выпутаться из курьёзного положения. Весёлая комедия с шутками, пародией и сатирой.|a funny comedy, smiling faces and hilarious situations in bright colors|комеди юмор смешн забавн пароди сатир
криминал|Гангстеры и преступники замышляют ограбление банка. Мафия, криминальный мир и разборки бандитов.|Полицейский, мошенники и воры, тюрьма и преступление. Полиция расследует дело о наркоторговле.|crime film about gangsters, cops, organized crime, heists and the mafia|криминал гангстер ограблен преступни мафи бандит мошенни
мелодрама|Мужчина и женщина встречаются и влюбляются друг в друга. Любовный треугольник, разлука и новая встреча.|История любви двух молодых людей. Страстный роман, свадьба, ревность, чувства и отношения влюблённых.|a romantic couple in love, embracing or kissing|мелодрам влюб романтическ любов люби возлюбленн
музыка|Музыканты создают группу, записывают альбом, выступают на концертах. История певца и его карьеры.|Пианист, композитор, певица или танцовщица мечтают о сцене. Музыка и выступления меняют их жизнь.|a musician, singer on stage, rock concert, piano or guitar|музык концерт певиц певец рок-груп оркестр композитор
мультфильм|Анимационный фильм о приключениях сказочных персонажей. Рисованный мультфильм.|Забавные говорящие звери и их друзья отправляются в невероятное путешествие. Кукольная анимация.|a colorful animated cartoon movie with drawn characters|мульт анимац рисованн
мюзикл|Музыкальная комедия. Герои поют и танцуют, рассказывая свою историю в песнях.|Мюзикл о том, как участники бродвейского шоу готовят новый спектакль. Песни и танцевальные номера.|a classic Broadway musical, dancing couples and glamorous chorus line|мюзикл бродве музыкальн танц песен
приключения|Отважные путешественники ищут сокровища на далёком острове. Экспедиция в джунгли полна опасностей.|Герои отправляются в далёкое путешествие и переживают невероятные приключения. Пираты, рыцари и исследователи.|adventurers on an epic journey, pirates, swords, jungle and treasure|приключен сокровищ пират экспедиц путешеств
семейный|Добрая история для детей и их родителей. Ребёнок и его верный пёс вместе преодолевают трудности.|Школьники, брат и сестра, каникулы и детские приключения. Маленький герой учится дружбе и доброте.|a wholesome children's movie with kids, parents, cute pets and happy families|семейн детск школьник мальчик девочк щенок
спорт|Спортсмен и его тренер готовятся к решающему соревнованию. Команде предстоит выиграть чемпионат.|Упорные тренировки ради победы в матче, боксёр на ринге, футбольная команда, гонки и олимпийские игры.|an athlete, sports competition, ball, boxing ring or racing car|спорт бокс чемпион соревнован футбол матч бейсбол хокке тренер
триллер|В напряжённом триллере герой вовлечён в опасную игру. Его преследуют, и под угрозой оказывается его жизнь.|Заговор, похищение, шантаж и смертельная опасность. Времени мало и никому нельзя доверять.|a tense suspense thriller, ominous shadows, a man on the run|триллер шантаж преследу заложник похищен
ужасы|В страшном доме происходят жуткие события. Духи и демоны возвращаются из мёртвых.|Кровавый маньяк убивает одного за другим. Жертв преследуют монстры, вампиры и зомби.|a scary horror movie with a monster, blood, skulls or a terrified screaming victim|ужас вирус зомби вампир демон маньяк кровав призрак
фантастика|Научная фантастика о будущем человечества. Космический корабль летит на другую планету, на Землю вторгаются пришельцы.|Учёные проводят эксперимент. Роботы, машина времени, фантастические технологии и катастрофы будущего.|a science fiction movie with aliens, spaceships, robots and futuristic technology|фантастик космич инопланет робот пришельц планет будущ
фильм-нуар|В ночном городе частный детектив знакомится с роковой женщиной и оказывается втянут в преступление.|Невиновного подозревают в убийстве. Предательство, шантаж, деньги и опасная красавица губят героя.|a black and white 1940s film noir, femme fatale, detective in fedora, dark shadows|нуар роков частн
фэнтези|В сказочном королевстве волшебник накладывает заклятие. Магия, колдуны, драконы и волшебные существа.|Герой попадает в другой мир. Чудеса, сверхъестественные силы и исполнение желаний меняют его судьбу.|an enchanted fairy tale world with magic, wizards, mythical creatures and dragons|фэнтез сказк сказоч волшеб магич колдун заклят чудес""".splitlines()


def words(rows, cues):
    def hits(text, stems):
        text = text.lower().replace("ё", "е")
        tokens = re.findall(r"[а-яa-z]+", text)
        return sum(t.startswith(stems) for t in tokens)
    patterns = [tuple(x[4].split()) for x in cues]
    return np.array([[hits(r["Description"], pat) for pat in patterns] for r in rows], dtype=np.float32)


@torch.inference_mode()
def encode_cues():
    rows, labels, *_ = read_data()
    cues = [c.split("|") for c in CUES]
    assert [c[0] for c in cues] == list(labels) and all(len(c)==5 for c in cues)
    path = CACHE / "genre_cues.npz"
    if path.exists():
        raise FileExistsError(path)
    torch.set_num_threads(4)
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    scores = {"words": np.log1p(words(rows, cues))}
    for key in ("ros", "e5", "clip", "siglip"):
        folder = ROOT / "inputs" / key
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = AutoModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                           attn_implementation="eager").eval().to(dev)
        if key in ("e5", "ros"):
            prompts = [{"Description": t} for g, a, b, _, _ in cues
                       for t in (a, b, f"Жанр фильма — {g}. {a} {b}")]
            vectors = batch_text(key, model, tok, prompts, dev)["x"]
        else:
            prompts = [s for g, c in zip(GENRES, cues) for s in (
                f"Movie poster, {c[3]}.", f"A {g} movie starring {c[3]}.",
                f"An old DVD cover for a {g} film depicting {c[3]}.")]
            batch = tok(prompts, max_length=64, padding="max_length", truncation=True, return_tensors="pt")
            kwargs = {"input_ids": batch.input_ids.to(dev)}
            if key == "clip":
                kwargs["attention_mask"] = batch.attention_mask.to(dev)
            vectors = normalize(model.get_text_features(**kwargs).float()).cpu().numpy()
        del model
        with np.load(CACHE / (key+".npz")) as f:
            assert f["ids"].tolist() == [r["Id"] for r in rows]
            a = (f["x"] @ vectors.T).reshape(len(rows), len(labels), -1)
        scores[key] = a.mean(2)
        assert np.isfinite(a).all()
        print("Genre prototypes", key, a.shape, flush=True)
    np.savez(path, **scores, labels=labels, ids=[r["Id"] for r in rows])


if __name__ == "__main__":
    encode_cues()
