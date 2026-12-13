# NOTICE — attribuzione e modifiche

**Progetto originale:** MiroFish — https://github.com/666ghj/MiroFish
**Licenza:** GNU Affero General Public License v3.0 (il testo è in `LICENSE`, invariato)
**Questo fork:** MiroFish Italiano (github.com/theblackcloud-ai/mirofish-italiano) — traduzione italiana di interfaccia e prompt

La AGPL-3.0 (art. 5) chiede che le versioni modificate riportino le modifiche e la data. Questo
file assolve a quell'obbligo.

## Modifiche

**Dicembre 2026 — traduzione italiana**

- `backend/app/**`: traduzione in italiano delle stringhe destinate al modello e all'utente —
  prompt di generazione dell'ontologia, generazione delle personalità, configurazione della
  simulazione, esecuzione della simulazione, strumenti di memoria, generazione del report,
  messaggi di stato ed errore. Nessuna modifica alla logica: stesse funzioni, stessi parametri,
  stessi schemi JSON.
- `locales/it.json`: nuova traduzione completa dell'interfaccia (631 chiavi).
- `locales/languages.json`: ridotto a `it` ed `en`.
- `frontend/src/i18n/index.js`: italiano come lingua predefinita, con verifica della lingua
  salvata nel browser.
- `frontend/index.html`: titolo e descrizione in italiano.

## Cosa non è stato toccato

- L'architettura, le API, il formato dei dati e le dipendenze.
- Il testo della licenza.
- Ogni riferimento agli autori originali.

## Nota sui dati

Questo repository contiene **solo codice**. Non contiene dati di simulazioni, documenti caricati,
chiavi o configurazioni private: chi lo usa porta i propri.
