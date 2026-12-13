# MiroFish Italiano

**MiroFish in italiano: prompt e interfaccia tradotti, due sole lingue (italiano e inglese).**

Questo è un fork di [MiroFish](https://github.com/666ghj/MiroFish) — motore di previsione a sciame
che, da un documento, costruisce un mondo parallelo di agenti e ne simula l'evoluzione — con una
differenza sola, ma sostanziale: **il motore scrive in italiano**.

Nel progetto originale i prompt che guidano il modello sono in cinese, quindi ogni contenuto
generato (personalità degli agenti, riassunti, report) nasce in cinese, e nessuna istruzione
aggiunta al momento della chiamata cambia la lingua. Qui i prompt sono stati tradotti: i contenuti
scendono già in italiano, alla fonte.

## Cosa è cambiato rispetto all'originale

1. **Prompt e messaggi del backend tradotti** in italiano (file per file, con protezione dei
   segnaposto, delle f-string e delle chiavi JSON).
2. **Traduzione dell'interfaccia**: `locales/it.json` (631 chiavi) accanto a `en.json`.
3. **Solo due lingue**: `locales/languages.json` contiene `it` ed `en`. Le altre sono state tolte
   e i loro file spostati fuori dalla compilazione, così non restano nel pacchetto.
4. **Italiano come lingua di partenza**, con ritorno automatico all'italiano se il browser
   conserva una lingua non più disponibile.
5. **Titolo e descrizione della pagina** in italiano.

Nessuna modifica alla logica: le funzioni, le API e la struttura dei dati sono quelle originali.

Repository: https://github.com/theblackcloud-ai/mirofish-italiano

## Requisiti

Gli stessi del progetto originale: Docker (o Python 3.11 + Node), una chiave per un modello
compatibile OpenAI (noi lo facciamo girare con DeepSeek) e una chiave **Zep** per la memoria.

## Avvio rapido

```bash
cp .env.example .env      # se non c'è, creare .env con:
                          # LLM_BASE_URL=...  LLM_API_KEY=...  LLM_MODEL_NAME=...  ZEP_API_KEY=...

docker run -d --name miroflisky \
  --env-file .env -p 3100:3000 -p 5001:5001 \
  -v "$PWD/backend/uploads:/app/backend/uploads" \
  <immagine-o-build-locale>
```

Interfaccia compilata: dalla cartella `frontend/`, `npm ci && VITE_API_BASE_URL="/" npx vite build`.
Le chiamate vanno servite **same-origin** (nginx: `/` statico, `/api/` in proxy verso la porta 5001),
altrimenti il browser cerca `localhost:5001` e non trova nulla.

## Licenza e attribuzione

Codice derivato da MiroFish, distribuito con **GNU Affero General Public License v3.0** (vedi
`LICENSE`). Le modifiche sono descritte in `NOTICE.md`, come richiede la licenza. Il merito del
motore è degli autori originali; la traduzione e l'adattamento italiano sono nostri.

Se fai girare questo fork come servizio in rete, la AGPL ti chiede di mettere a disposizione il
sorgente della versione che stai usando: questo repository è quel sorgente.
