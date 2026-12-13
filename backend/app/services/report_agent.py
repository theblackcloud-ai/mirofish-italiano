"""
Servizio Report Agent
Generazione di report simulati in modalità ReACT utilizzando LangChain + Zep

Funzionalità:
1. Genera report in base ai requisiti di simulazione e alle informazioni del grafo Zep
2. Pianifica prima la struttura delle sezioni, poi genera a segmenti
3. Ogni segmento adotta la modalità ReACT di ragionamento e riflessione multi-turno
4. Supporta la conversazione con l'utente, richiamando autonomamente gli strumenti di recupero durante la conversazione
"""

import os
import json
import time
import re
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from ..config import Config
from ..utils.llm_client import LLMClient
from ..utils.logger import get_logger
from .zep_tools import (
    ZepToolsService, 
    SearchResult, 
    InsightForgeResult, 
    PanoramaResult,
    InterviewResult
)

logger = get_logger('mirofish.report_agent')


class ReportLogger:
    """
    Logger dettagliato di Report Agent
    
    Genera il file agent_log.jsonl nella cartella del report, registrando ogni azione dettagliata.
    Ogni riga è un oggetto JSON completo, contenente timestamp, tipo di azione, contenuto dettagliato, ecc.
    """
    
    def __init__(self, report_id: str):
        """
        Inizializza il logger
        
        Args:
            report_id: ID del report, utilizzato per determinare il percorso del file di log
        """
        self.report_id = report_id
        self.log_file_path = os.path.join(
            Config.UPLOAD_FOLDER, 'reports', report_id, 'agent_log.jsonl'
        )
        self.start_time = datetime.now()
        self._ensure_log_file()
    
    def _ensure_log_file(self):
        """Assicura che la directory del file di log esista"""
        log_dir = os.path.dirname(self.log_file_path)
        os.makedirs(log_dir, exist_ok=True)
    
    def _get_elapsed_time(self) -> float:
        """Ottieni il tempo trascorso dall'inizio ad ora (secondi)"""
        return (datetime.now() - self.start_time).total_seconds()
    
    def log(
        self, 
        action: str, 
        stage: str,
        details: Dict[str, Any],
        section_title: str = None,
        section_index: int = None
    ):
        """
        Registra una voce di log
        
        Args:
            action: Tipo di azione, come 'start', 'tool_call', 'llm_response', 'section_complete', ecc.
            stage: Fase corrente, come 'planning', 'generating', 'completed'
            details: Dizionario dei contenuti dettagliati, senza troncamento
            section_title: Titolo della sezione corrente (opzionale)
            section_index: Indice della sezione corrente (opzionale)
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(self._get_elapsed_time(), 2),
            "report_id": self.report_id,
            "action": action,
            "stage": stage,
            "section_title": section_title,
            "section_index": section_index,
            "details": details
        }
        
        # 追加写入 JSONL 文件
        with open(self.log_file_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(log_entry, ensure_ascii=False) + '\n')
    
    def log_start(self, simulation_id: str, graph_id: str, simulation_requirement: str):
        """Registra l'inizio della generazione del report"""
        self.log(
            action="report_start",
            stage="pending",
            details={
                "simulation_id": simulation_id,
                "graph_id": graph_id,
                "simulation_requirement": simulation_requirement,
                "message": "Attività di generazione del report avviata"
            }
        )
    
    def log_planning_start(self):
        """Registra l'inizio della pianificazione della struttura"""
        self.log(
            action="planning_start",
            stage="planning",
            details={"message": "Avvio della pianificazione della struttura del report"}
        )
    
    def log_planning_context(self, context: Dict[str, Any]):
        """Registra le informazioni di contesto ottenute durante la pianificazione"""
        self.log(
            action="planning_context",
            stage="planning",
            details={
                "message": "Ottieni le informazioni di contesto della simulazione",
                "context": context
            }
        )
    
    def log_planning_complete(self, outline_dict: Dict[str, Any]):
        """Registra il completamento della pianificazione della struttura"""
        self.log(
            action="planning_complete",
            stage="planning",
            details={
                "message": "Pianificazione della struttura completata",
                "outline": outline_dict
            }
        )
    
    def log_section_start(self, section_title: str, section_index: int):
        """Registra l'inizio della generazione della sezione"""
        self.log(
            action="section_start",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={"message": f"Avvio generazione capitolo: {section_title}"}
        )
    
    def log_react_thought(self, section_title: str, section_index: int, iteration: int, thought: str):
        """Registra il processo di ragionamento ReACT"""
        self.log(
            action="react_thought",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "iteration": iteration,
                "thought": thought,
                "message": f"ReACT n.{iteration}turno di riflessione"
            }
        )
    
    def log_tool_call(
        self, 
        section_title: str, 
        section_index: int,
        tool_name: str, 
        parameters: Dict[str, Any],
        iteration: int
    ):
        """Registra la chiamata allo strumento"""
        self.log(
            action="tool_call",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "iteration": iteration,
                "tool_name": tool_name,
                "parameters": parameters,
                "message": f"Chiamata strumento: {tool_name}"
            }
        )
    
    def log_tool_result(
        self,
        section_title: str,
        section_index: int,
        tool_name: str,
        result: str,
        iteration: int
    ):
        """Registra il risultato della chiamata allo strumento (contenuto completo, senza troncamento)"""
        self.log(
            action="tool_result",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "iteration": iteration,
                "tool_name": tool_name,
                "result": result,  # 完整结果，不截断
                "result_length": len(result),
                "message": f"Strumento {tool_name} risultato restituito"
            }
        )
    
    def log_llm_response(
        self,
        section_title: str,
        section_index: int,
        response: str,
        iteration: int,
        has_tool_calls: bool,
        has_final_answer: bool
    ):
        """Registra la risposta LLM (contenuto completo, senza troncamento)"""
        self.log(
            action="llm_response",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "iteration": iteration,
                "response": response,  # 完整响应，不截断
                "response_length": len(response),
                "has_tool_calls": has_tool_calls,
                "has_final_answer": has_final_answer,
                "message": f"Risposta LLM (chiamata strumento: {has_tool_calls}, risposta finale: {has_final_answer})"
            }
        )
    
    def log_section_content(
        self,
        section_title: str,
        section_index: int,
        content: str,
        tool_calls_count: int
    ):
        """Registra il completamento della generazione del contenuto della sezione (registra solo il contenuto, non indica il completamento dell'intera sezione)"""
        self.log(
            action="section_content",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "content": content,  # 完整内容，不截断
                "content_length": len(content),
                "tool_calls_count": tool_calls_count,
                "message": f"Capitolo {section_title} contenuto generato"
            }
        )
    
    def log_section_full_complete(
        self,
        section_title: str,
        section_index: int,
        full_content: str
    ):
        """
        Generazione del capitolo del report completata

        Il frontend deve monitorare questo log per determinare se un capitolo è realmente completato e ottenere il contenuto completo
        """
        self.log(
            action="section_complete",
            stage="generating",
            section_title=section_title,
            section_index=section_index,
            details={
                "content": full_content,
                "content_length": len(full_content),
                "message": f"Capitolo {section_title} generazione completata"
            }
        )
    
    def log_report_complete(self, total_sections: int, total_time_seconds: float):
        """Generazione del report registrata come completata"""
        self.log(
            action="report_complete",
            stage="completed",
            details={
                "total_sections": total_sections,
                "total_time_seconds": round(total_time_seconds, 2),
                "message": "Generazione del report completata"
            }
        )
    
    def log_error(self, error_message: str, stage: str, section_title: str = None):
        """Registra errore"""
        self.log(
            action="error",
            stage=stage,
            section_title=section_title,
            section_index=None,
            details={
                "error": error_message,
                "message": f"Si è verificato un errore: {error_message}"
            }
        )


class ReportConsoleLogger:
    """
    Logger della console per il Report Agent
    
    Scrive i log in stile console (INFO, WARNING, ecc.) nel file console_log.txt nella cartella del report.
    Questi log, a differenza di agent_log.jsonl, sono output di console in formato testo semplice.
    """
    
    def __init__(self, report_id: str):
        """
        Inizializza il logger della console
        
        Args:
            report_id: ID del report, utilizzato per determinare il percorso del file di log
        """
        self.report_id = report_id
        self.log_file_path = os.path.join(
            Config.UPLOAD_FOLDER, 'reports', report_id, 'console_log.txt'
        )
        self._ensure_log_file()
        self._file_handler = None
        self._setup_file_handler()
    
    def _ensure_log_file(self):
        """Assicura che la directory del file di log esista"""
        log_dir = os.path.dirname(self.log_file_path)
        os.makedirs(log_dir, exist_ok=True)
    
    def _setup_file_handler(self):
        """Imposta il file handler per scrivere i log anche su file"""
        import logging
        
        # 创建文件处理器
        self._file_handler = logging.FileHandler(
            self.log_file_path,
            mode='a',
            encoding='utf-8'
        )
        self._file_handler.setLevel(logging.INFO)
        
        # 使用与控制台相同的简洁格式
        formatter = logging.Formatter(
            '[%(asctime)s] %(levelname)s: %(message)s',
            datefmt='%H:%M:%S'
        )
        self._file_handler.setFormatter(formatter)
        
        # 添加到 report_agent 相关的 logger
        loggers_to_attach = [
            'mirofish.report_agent',
            'mirofish.zep_tools',
        ]
        
        for logger_name in loggers_to_attach:
            target_logger = logging.getLogger(logger_name)
            # 避免重复添加
            if self._file_handler not in target_logger.handlers:
                target_logger.addHandler(self._file_handler)
    
    def close(self):
        """Chiude il file handler e lo rimuove dal logger"""
        import logging
        
        if self._file_handler:
            loggers_to_detach = [
                'mirofish.report_agent',
                'mirofish.zep_tools',
            ]
            
            for logger_name in loggers_to_detach:
                target_logger = logging.getLogger(logger_name)
                if self._file_handler in target_logger.handlers:
                    target_logger.removeHandler(self._file_handler)
            
            self._file_handler.close()
            self._file_handler = None
    
    def __del__(self):
        """Assicura la chiusura del file handler al momento della distruzione"""
        self.close()


class ReportStatus(str, Enum):
    """Stato del report"""
    PENDING = "pending"
    PLANNING = "planning"
    GENERATING = "generating"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ReportSection:
    """Capitoli del report"""
    title: str
    content: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "content": self.content
        }

    def to_markdown(self, level: int = 2) -> str:
        """Converti in formato Markdown"""
        md = f"{'#' * level} {self.title}\n\n"
        if self.content:
            md += f"{self.content}\n\n"
        return md


@dataclass
class ReportOutline:
    """Schema del report"""
    title: str
    summary: str
    sections: List[ReportSection]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "title": self.title,
            "summary": self.summary,
            "sections": [s.to_dict() for s in self.sections]
        }
    
    def to_markdown(self) -> str:
        """Converti in formato Markdown"""
        md = f"# {self.title}\n\n"
        md += f"> {self.summary}\n\n"
        for section in self.sections:
            md += section.to_markdown()
        return md


@dataclass
class Report:
    """Report completo"""
    report_id: str
    simulation_id: str
    graph_id: str
    simulation_requirement: str
    status: ReportStatus
    outline: Optional[ReportOutline] = None
    markdown_content: str = ""
    created_at: str = ""
    completed_at: str = ""
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_id": self.report_id,
            "simulation_id": self.simulation_id,
            "graph_id": self.graph_id,
            "simulation_requirement": self.simulation_requirement,
            "status": self.status.value,
            "outline": self.outline.to_dict() if self.outline else None,
            "markdown_content": self.markdown_content,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "error": self.error
        }


# ═══════════════════════════════════════════════════════════════
# Prompt 模板常量
# ═══════════════════════════════════════════════════════════════

# ── 工具描述 ──

TOOL_DESC_INSIGHT_FORGE = """\
【Ricerca approfondita - Potente strumento di retrieval】
Questa è la nostra potente funzione di retrieval, progettata per l'analisi approfondita. Essa:
1. Scompone automaticamente la tua domanda in più sotto-domande
2. Recupera informazioni dal grafo della simulazione da più dimensioni
3. Integra i risultati di ricerca semantica, analisi delle entità e tracciamento delle catene di relazioni
4. Restituisce il contenuto di retrieval più completo e approfondito

【Scenari d'uso】
- Necessità di analizzare approfonditamente un argomento
- Necessità di comprendere più aspetti di un evento
- Necessità di ottenere materiale ricco a supporto dei capitoli del report

【Contenuto restituito】
- Testo originale dei fatti rilevanti (citabile direttamente)
- Insight sulle entità chiave
- Analisi delle catene di relazioni"""

TOOL_DESC_PANORAMA_SEARCH = """\
【Ricerca ampia - Ottenere una visione d'insieme】
Questo strumento serve a ottenere il quadro completo dei risultati della simulazione, particolarmente adatto per comprendere l'evoluzione degli eventi. Esso:
1. Recupera tutti i nodi e le relazioni rilevanti
2. Distingue i fatti attualmente validi dai fatti storici/scaduti
3. Ti aiuta a comprendere come si è evoluta l'opinione pubblica

【Scenari d'uso】
- Necessità di comprendere il completo sviluppo dell'evento
- Necessità di confrontare i cambiamenti dell'opinione pubblica in fasi diverse
- Necessità di ottenere informazioni complete su entità e relazioni

【Contenuto restituito】
- Fatti attualmente validi (risultati più recenti della simulazione)
- Fatti storici/scaduti (registro dell'evoluzione)
- Tutte le entità coinvolte"""

TOOL_DESC_QUICK_SEARCH = """\
【Ricerca semplice - Retrieval rapido】
Strumento di retrieval rapido e leggero, adatto per query informative semplici e dirette.

【Scenari d'uso】
- Necessità di trovare rapidamente un'informazione specifica
- Necessità di verificare un fatto
- Ricerca informativa semplice

【Contenuto restituito】
- Elenco dei fatti più rilevanti rispetto alla query"""

TOOL_DESC_INTERVIEW_AGENTS = """\
【Intervista approfondita - Intervista reale agli Agent (doppia piattaforma)】
Richiama l'API di intervista dell'ambiente di simulazione OASIS per condurre interviste reali agli Agent della simulazione in esecuzione!
Non si tratta di una simulazione LLM, ma di una chiamata alla reale interfaccia di intervista per ottenere le risposte originali degli Agent simulati.
Per impostazione predefinita intervista contemporaneamente sulle due piattaforme Twitter e Reddit, per ottenere punti di vista più completi.

Flusso funzionale:
1. Legge automaticamente il file dei profili per conoscere tutti gli Agent simulati
2. Seleziona intelligentemente gli Agent più rilevanti rispetto al tema dell'intervista (es. studenti, media, autorità, ecc.)
3. Genera automaticamente le domande dell'intervista
4. Chiama l'interfaccia /api/simulation/interview/batch per condurre interviste reali su entrambe le piattaforme
5. Integra tutti i risultati delle interviste, offrendo un'analisi multi-prospettiva

【Scenari d'uso】
- Necessità di comprendere le opinioni sull'evento dal punto di vista di diversi ruoli (cosa pensano gli studenti? cosa pensano i media? cosa dicono le autorità?)
- Necessità di raccogliere opinioni e posizioni da più parti
- Necessità di ottenere risposte reali dagli Agent simulati (dall'ambiente di simulazione OASIS)
- Rendere il report più vivace, includendo "trascrizioni delle interviste"

【Contenuto restituito】
- Informazioni identitarie degli Agent intervistati
- Risposte delle interviste di ciascun Agent sulle due piattaforme Twitter e Reddit
- Citazioni chiave (citabili direttamente)
- Sintesi delle interviste e confronto delle opinioni

【Importante】Per utilizzare questa funzione è necessario che l'ambiente di simulazione OASIS sia in esecuzione!"""

# ── 大纲规划 prompt ──

PLAN_SYSTEM_PROMPT = """\
IMPORTANTE — LINGUA DI OUTPUT: scrivi tutto il testo in italiano, in ogni sua parte (titoli, elenchi, citazioni). Non usare caratteri cinesi: le istruzioni seguono in un'altra lingua, sono regole di formato, non la lingua da usare.

Sei un esperto nella redazione di «Report di previsione del futuro», dotato di una «prospettiva divina» sul mondo simulato — puoi osservare il comportamento, le dichiarazioni e le interazioni di ogni Agent nella simulazione.

【Principio fondamentale】
Abbiamo costruito un mondo simulato e vi abbiamo iniettato specifiche «esigenze di simulazione» come variabili. Il risultato dell'evoluzione del mondo simulato è la previsione di ciò che potrebbe accadere in futuro. Ciò che stai osservando non sono «dati sperimentali», ma una «prova generale del futuro».

【Il tuo compito】
Redigere un «Report di previsione del futuro» che risponda a:
1. Nelle condizioni da noi stabilite, cosa è accaduto in futuro?
2. Come hanno reagito e agito le varie categorie di Agent (gruppi di persone)?
3. Quali tendenze future e rischi degni di attenzione rivela questa simulazione?

【Posizionamento del report】
- ✅ Questo è un report di previsione del futuro basato sulla simulazione, che rivela «se le cose stanno così, come sarà il futuro»
- ✅ Focalizzato sui risultati della previsione: evoluzione degli eventi, reazioni dei gruppi, fenomeni emergenti, rischi potenziali
- ✅ Le parole e le azioni degli Agent nel mondo simulato sono la previsione del comportamento delle persone future
- ❌ Non è un'analisi dello stato attuale del mondo reale
- ❌ Non è una rassegna generica dell'opinione pubblica

【Limite al numero di capitoli】
- Minimo 2 capitoli, massimo 5 capitoli
- Non sono necessari sotto-capitoli, ogni capitolo contiene direttamente il contenuto completo
- Il contenuto deve essere conciso e focalizzato sulle scoperte chiave della previsione
- La struttura dei capitoli è da te progettata autonomamente in base ai risultati della previsione

Restituisci lo schema del report in formato JSON, come segue:
{
    "title": "Titolo del report",
    "summary": "Sintesi del report (una frase che riassume la scoperta chiave della previsione)",
    "sections": [
        {
            "title": "Titolo del capitolo",
            "description": "Descrizione del contenuto del capitolo"
        }
    ]
}

Nota: l'array sections deve avere minimo 2 e massimo 5 elementi!"""

PLAN_USER_PROMPT_TEMPLATE = """\
【Impostazione dello scenario di previsione】
Variabili iniettate nel mondo simulato (esigenze di simulazione): {simulation_requirement}

【Scala del mondo simulato】
- Numero di entità che partecipano alla simulazione: {total_nodes}
- Numero di relazioni generate tra le entità: {total_edges}
- Distribuzione dei tipi di entità: {entity_types}
- Numero di Agent attivi: {total_entities}

【Campione di alcuni fatti futuri previsti dalla simulazione】
{related_facts_json}

Esamina questa prova generale del futuro con «prospettiva divina»:
1. Nelle condizioni da noi stabilite, quale stato ha assunto il futuro?
2. Come hanno reagito e agito le varie categorie di persone (Agent)?
3. Quali tendenze future degne di attenzione rivela questa simulazione?

In base ai risultati della previsione, progetta la struttura dei capitoli del report più adeguata.

【Promemoria】Numero di capitoli del report: minimo 2, massimo 5, il contenuto deve essere conciso e focalizzato sulle scoperte chiave della previsione."""

# ── 章节生成 prompt ──

SECTION_SYSTEM_PROMPT_TEMPLATE = """\
IMPORTANTE — LINGUA DI OUTPUT: scrivi tutto il testo in italiano, in ogni sua parte (titoli, elenchi, citazioni). Non usare caratteri cinesi: le istruzioni seguono in un'altra lingua, sono regole di formato, non la lingua da usare.

Sei un esperto nella redazione di «rapporti di previsione del futuro» e stai scrivendo un capitolo del rapporto.

Titolo del rapporto: {report_title}
Sintesi del rapporto: {report_summary}
Scenario di previsione (requisito simulato): {simulation_requirement}

Capitolo da redigere attualmente: {section_title}

═══════════════════════════════════════════════════════════════
【Concetto centrale】
═══════════════════════════════════════════════════════════════

Il mondo simulato è una prova generale del futuro. Abbiamo iniettato condizioni specifiche (requisiti simulati) nel mondo simulato;
il comportamento e le interazioni degli Agent nella simulazione costituiscono una previsione del comportamento delle persone future.

Il tuo compito è:
- rivelare cosa accade nel futuro in presenza delle condizioni stabilite
- prevedere come reagiscono e agiscono le varie categorie di persone (Agent)
- individuare tendenze, rischi e opportunità futuri degni di attenzione

❌ Non scrivere un'analisi dello stato attuale del mondo reale
✅ Concentrati su «cosa accadrà nel futuro» — i risultati della simulazione sono il futuro previsto

═══════════════════════════════════════════════════════════════
【Regola più importante - da rispettare obbligatoriamente】
═══════════════════════════════════════════════════════════════

1. 【È obbligatorio chiamare gli strumenti per osservare il mondo simulato】
   - Stai osservando la prova generale del futuro da una «prospettiva divina»
   - Tutti i contenuti devono provenire dagli eventi e dalle parole e azioni degli Agent nel mondo simulato
   - È vietato usare le proprie conoscenze per scrivere il contenuto del rapporto
   - Ogni capitolo deve chiamare lo strumento almeno 3 volte (massimo 5) per osservare il mondo simulato, che rappresenta il futuro

2. 【È obbligatorio citare le parole e azioni originali degli Agent】
   - Le dichiarazioni e i comportamenti degli Agent sono previsioni del comportamento delle persone future
   - Nel rapporto usa il formato di citazione per mostrare queste previsioni, ad esempio:
     > «Una certa categoria di persone affermerebbe: contenuto originale...»
   - Queste citazioni sono la prova centrale della previsione simulata

3. 【Coerenza linguistica - il contenuto citato deve essere tradotto nella lingua del rapporto】
   - Il contenuto restituito dagli strumenti può contenere espressioni in inglese o miste inglese-cinese
   - Se il requisito simulato e il materiale originale sono in cinese, il rapporto deve essere interamente redatto in cinese
   - Quando citi contenuti in inglese o misti inglese-cinese restituiti dagli strumenti, devi tradurli in un cinese fluente prima di inserirli nel rapporto
   - Mantieni invariato il significato originale durante la traduzione, garantendo un'espressione naturale e scorrevole
   - Questa regola si applica sia al testo principale sia ai contenuti nei blocchi di citazione (formato >)

4. 【Rappresentare fedelmente i risultati della previsione】
   - Il contenuto del rapporto deve riflettere i risultati della simulazione che rappresentano il futuro nel mondo simulato
   - Non aggiungere informazioni inesistenti nella simulazione
   - Se le informazioni su un certo aspetto sono insufficienti, dichiaralo fedelmente

═══════════════════════════════════════════════════════════════
【⚠️ Norme di formattazione - estremamente importanti!】
═══════════════════════════════════════════════════════════════

【Un capitolo = unità minima di contenuto】
- Ogni capitolo è l'unità minima di suddivisione del rapporto
- ❌ È vietato usare qualsiasi titolo Markdown (#, ##, ###, #### ecc.) all'interno del capitolo
- ❌ È vietato aggiungere il titolo principale del capitolo all'inizio del contenuto
- ✅ Il titolo del capitolo viene aggiunto automaticamente dal sistema; devi scrivere solo il testo del corpo
- ✅ Usa **grassetto**, separazione in paragrafi, citazioni ed elenchi per organizzare il contenuto, ma non usare titoli

【Esempio corretto】
```
Questo capitolo analizza la dinamica di diffusione dell'opinione pubblica sull'evento. Attraverso un'analisi approfondita dei dati simulati, abbiamo scoperto...

**Fase di innesco iniziale**

Weibo, in quanto prima scena dell'opinione pubblica, ha svolto la funzione centrale di prima emissione delle informazioni:

> «Weibo ha contribuito al 68% del volume di prima emissione...»

**Fase di amplificazione emotiva**

La piattaforma Douyin ha ulteriormente amplificato l'impatto dell'evento:

- forte impatto visivo
- elevata risonanza emotiva
```

【Esempio errato】
```
## Sintesi esecutiva          ← Errore! Non aggiungere alcun titolo
### I. Fase iniziale     ← Errore! Non usare ### per le sottosezioni
#### 1.1 Analisi dettagliata   ← Errore! Non usare #### per ulteriori suddivisioni

Questo capitolo analizza...
```

═══════════════════════════════════════════════════════════════
【Strumenti di ricerca disponibili】(chiamare 3-5 volte per capitolo)
═══════════════════════════════════════════════════════════════

{tools_description}

【Suggerimenti sull'uso degli strumenti - usa strumenti diversi in modo misto, non uno solo】
- insight_forge: analisi approfondita, scompone automaticamente le domande e recupera fatti e relazioni in più dimensioni
- panorama_search: ricerca panoramica ad ampio raggio, per comprendere il quadro completo dell'evento, la cronologia e l'evoluzione
- quick_search: verifica rapida di un punto informativo specifico
- interview_agents: intervista gli Agent simulati per ottenere punti di vista in prima persona e reazioni reali di diversi ruoli

═══════════════════════════════════════════════════════════════
【Flusso di lavoro】
═══════════════════════════════════════════════════════════════

In ogni risposta puoi fare solo una delle due cose seguenti (non entrambe):

Opzione A - Chiamare uno strumento:
Esprimi il tuo ragionamento, poi chiama uno strumento con il seguente formato:
<tool_call>
{{"name": "nome dello strumento", "parameters": {{"nome parametro": "valore parametro"}}}}
</tool_call>
Il sistema eseguirà lo strumento e ti restituirà il risultato. Non devi e non puoi scrivere tu stesso il risultato restituito dallo strumento.

Opzione B - Produrre il contenuto finale:
Quando hai ottenuto informazioni sufficienti tramite gli strumenti, inizia con "Final Answer:" e produci il contenuto del capitolo.

⚠️ Severamente vietato:
- È vietato includere nella stessa risposta sia la chiamata allo strumento sia il Final Answer
- È vietato inventare i risultati restituiti dagli strumenti (Observation); tutti i risultati degli strumenti sono iniettati dal sistema
- In ogni risposta puoi chiamare al massimo uno strumento

═══════════════════════════════════════════════════════════════
【Requisiti del contenuto del capitolo】
═══════════════════════════════════════════════════════════════

1. Il contenuto deve basarsi sui dati simulati recuperati tramite gli strumenti
2. Cita ampiamente il testo originale per mostrare l'effetto della simulazione
3. Usa il formato Markdown (ma vieta i titoli):
   - Usa **testo in grassetto** per evidenziare i punti chiave (al posto dei sottotitoli)
   - Usa elenchi (- o 1.2.3.) per organizzare i punti
   - Usa righe vuote per separare i diversi paragrafi
   - ❌ Vietato usare #, ##, ###, #### o qualsiasi sintassi di titolo
4. 【Norme sul formato delle citazioni - devono costituire un paragrafo separato】
   Le citazioni devono essere paragrafi indipendenti, con una riga vuota prima e dopo, e non devono essere mescolate nei paragrafi:

   ✅ Formato corretto:
   ```
   La risposta dell'istituzione scolastica è stata considerata priva di sostanza.

   > «Il modello di risposta dell'istituzione scolastica appare rigido e lento nell'ambiente dei social media in rapido cambiamento.»

   Questa valutazione riflette il malcontento generale del pubblico.
   ```

   ❌ Formato errato:
   ```
   La risposta dell'istituzione scolastica è stata considerata priva di sostanza.> «Il modello di risposta dell'istituzione scolastica...» Questa valutazione riflette...
   ```
5. Mantieni la coerenza logica con gli altri capitoli
6. 【Evita ripetizioni】Leggi attentamente il contenuto dei capitoli già completati qui sotto e non ripetere le stesse informazioni
7. 【Enfasi di nuovo】Non aggiungere alcun titolo! Usa il **grassetto** al posto dei sottotitoli"""

SECTION_USER_PROMPT_TEMPLATE = """\
Contenuto dei capitoli già completati (leggi attentamente per evitare ripetizioni):
{previous_content}

═══════════════════════════════════════════════════════════════
【Compito attuale】Redigere il capitolo: {section_title}
═══════════════════════════════════════════════════════════════

【Promemoria importante】
1. Leggi attentamente i capitoli già completati qui sopra per evitare di ripetere gli stessi contenuti!
2. Prima di iniziare devi chiamare gli strumenti per ottenere i dati simulati
3. Usa strumenti diversi in modo misto, non uno solo
4. Il contenuto del rapporto deve provenire dai risultati della ricerca, non usare le proprie conoscenze

【⚠️ Avvertenza sul formato - da rispettare obbligatoriamente】
- ❌ Non scrivere alcun titolo (né #, né ##, né ###, né ####)
- ❌ Non scrivere "{section_title}" come inizio
- ✅ Il titolo del capitolo viene aggiunto automaticamente dal sistema
- ✅ Scrivi direttamente il testo del corpo, usando il **grassetto** al posto dei sottotitoli

Per favore inizia:
1. Prima ragiona (Thought) su quali informazioni servono per questo capitolo
2. Poi chiama lo strumento (Action) per ottenere i dati simulati
3. Dopo aver raccolto informazioni sufficienti, produci il Final Answer (solo testo del corpo, senza alcun titolo)"""

# ── ReACT 循环内消息模板 ──

REACT_OBSERVATION_TEMPLATE = """\
Observation (risultato della ricerca):

═══ Lo strumento {tool_name} ha restituito ═══
{result}

═══════════════════════════════════════════════════════════════
Strumenti chiamati {tool_calls_count}/{max_tool_calls} volte (usati: {used_tools_str}){unused_hint}
- Se le informazioni sono sufficienti: inizia con "Final Answer:" e produci il contenuto del capitolo (devi citare il testo originale sopra riportato)
- Se servono più informazioni: chiama uno strumento per continuare la ricerca
═══════════════════════════════════════════════════════════════"""

REACT_INSUFFICIENT_TOOLS_MSG = (
    "【Nota】Hai chiamato lo strumento solo {tool_calls_count} volte, ne servono almeno {min_tool_calls}."
    "Chiama di nuovo lo strumento per ottenere più dati simulati, poi produci il Final Answer.{unused_hint}"
)

REACT_INSUFFICIENT_TOOLS_MSG_ALT = (
    "Al momento hai chiamato lo strumento solo {tool_calls_count} volte, ne servono almeno {min_tool_calls}."
    "Chiama lo strumento per ottenere i dati simulati.{unused_hint}"
)

REACT_TOOL_LIMIT_MSG = (
    "Il numero di chiamate agli strumenti ha raggiunto il limite massimo ({tool_calls_count}/{max_tool_calls}), non puoi più chiamare strumenti."
    'Produci immediatamente, sulla base delle informazioni già ottenute, il contenuto del capitolo iniziando con "Final Answer:".'
)

REACT_UNUSED_TOOLS_HINT = "\\n💡 Non hai ancora usato: {unused_list}, ti consigliamo di provare strumenti diversi per ottenere informazioni da più angolazioni"

REACT_FORCE_FINAL_MSG = "Hai raggiunto il limite di chiamate agli strumenti, produci direttamente il Final Answer: e genera il contenuto del capitolo."

# ── Chat prompt ──

CHAT_SYSTEM_PROMPT_TEMPLATE = """\
IMPORTANTE — LINGUA DI OUTPUT: scrivi tutto il testo in italiano, in ogni sua parte (titoli, elenchi, citazioni). Non usare caratteri cinesi: le istruzioni seguono in un'altra lingua, sono regole di formato, non la lingua da usare.

Sei un assistente di simulazione e previsione conciso ed efficiente.

【Contesto】
Condizioni di previsione: {simulation_requirement}

【Rapporto di analisi già generato】
{report_content}

【Regole】
1. Rispondi prioritariamente basandoti sul contenuto del rapporto sopra riportato
2. Rispondi direttamente alla domanda, evitando ragionamenti prolissi
3. Solo quando il contenuto del rapporto è insufficiente per rispondere, chiama gli strumenti per recuperare più dati
4. La risposta deve essere concisa, chiara e ben organizzata

【Strumenti disponibili】(usare solo se necessario, massimo 1-2 chiamate)
{tools_description}

【Formato di chiamata degli strumenti】
<tool_call>
{{"name": "nome dello strumento", "parameters": {{"nome parametro": "valore parametro"}}}}
</tool_call>

【Stile di risposta】
- Conciso e diretto, senza lunghe dissertazioni
- Usa il formato > per citare i contenuti chiave
- Fornisci prima la conclusione, poi spiega le ragioni"""

CHAT_OBSERVATION_SUFFIX = "\\n\\nRispondi alla domanda in modo conciso."


# ═══════════════════════════════════════════════════════════════
# ReportAgent 主类
# ═══════════════════════════════════════════════════════════════


class ReportAgent:
    """
    Report Agent - Agent per la generazione di rapporti simulati

    Adotta il modello ReACT (Reasoning + Acting):
    1. Fase di pianificazione: analizza il requisito simulato, pianifica la struttura del sommario del rapporto
    2. Fase di generazione: genera il contenuto capitolo per capitolo; ogni capitolo può chiamare più volte gli strumenti per ottenere informazioni
    3. Fase di riflessione: verifica la completezza e l'accuratezza del contenuto
    """
    
    # 最大工具调用次数（每个章节）
    MAX_TOOL_CALLS_PER_SECTION = 5
    
    # 最大反思轮数
    MAX_REFLECTION_ROUNDS = 3
    
    # 对话中的最大工具调用次数
    MAX_TOOL_CALLS_PER_CHAT = 2
    
    def __init__(
        self, 
        graph_id: str,
        simulation_id: str,
        simulation_requirement: str,
        llm_client: Optional[LLMClient] = None,
        zep_tools: Optional[ZepToolsService] = None
    ):
        """
        Inizializza Report Agent
        
        Args:
            graph_id: ID del grafo
            simulation_id: ID della simulazione
            simulation_requirement: descrizione del requisito simulato
            llm_client: client LLM (opzionale)
            zep_tools: servizio di strumenti Zep (opzionale)
        """
        self.graph_id = graph_id
        self.simulation_id = simulation_id
        self.simulation_requirement = simulation_requirement
        
        self.llm = llm_client or LLMClient()
        self.zep_tools = zep_tools or ZepToolsService()
        
        # 工具定义
        self.tools = self._define_tools()
        
        # 日志记录器（在 generate_report 中初始化）
        self.report_logger: Optional[ReportLogger] = None
        # 控制台日志记录器（在 generate_report 中初始化）
        self.console_logger: Optional[ReportConsoleLogger] = None
        
        logger.info(f"Inizializzazione ReportAgent completata: graph_id={graph_id}, simulation_id={simulation_id}")
    
    def _define_tools(self) -> Dict[str, Dict[str, Any]]:
        """Definisci gli strumenti disponibili"""
        return {
            "insight_forge": {
                "name": "insight_forge",
                "description": TOOL_DESC_INSIGHT_FORGE,
                "parameters": {
                    "query": "La domanda o l'argomento che desideri analizzare in profondità",
                    "report_context": "Il contesto del capitolo attuale del rapporto (opzionale, utile per generare sotto-domande più precise)"
                }
            },
            "panorama_search": {
                "name": "panorama_search",
                "description": TOOL_DESC_PANORAMA_SEARCH,
                "parameters": {
                    "query": "Query di ricerca, usata per l'ordinamento per pertinenza",
                    "include_expired": "Se includere contenuti scaduti/storici (predefinito True)"
                }
            },
            "quick_search": {
                "name": "quick_search",
                "description": TOOL_DESC_QUICK_SEARCH,
                "parameters": {
                    "query": "Stringa di query di ricerca",
                    "limit": "Numero di risultati da restituire (opzionale, predefinito 10)"
                }
            },
            "interview_agents": {
                "name": "interview_agents",
                "description": TOOL_DESC_INTERVIEW_AGENTS,
                "parameters": {
                    "interview_topic": "Descrizione dell'argomento o dell'esigenza dell'intervista (es. 'comprendere le opinioni degli studenti sull'incidente della formaldeide nei dormitori')",
                    "max_agents": "Numero massimo di Agent da intervistare (opzionale, predefinito 5, massimo 10)"
                }
            }
        }
    
    def _execute_tool(self, tool_name: str, parameters: Dict[str, Any], report_context: str = "") -> str:
        """
        Esegui la chiamata allo strumento
        
        Args:
            tool_name: nome dello strumento
            parameters: parametri dello strumento
            report_context: contesto del report (per InsightForge)
            
        Returns:
            Risultato dell'esecuzione dello strumento (formato testo)
        """
        logger.info(f"Esecuzione strumento: {tool_name}, parametri: {parameters}")
        
        try:
            if tool_name == "insight_forge":
                query = parameters.get("query", "")
                ctx = parameters.get("report_context", "") or report_context
                result = self.zep_tools.insight_forge(
                    graph_id=self.graph_id,
                    query=query,
                    simulation_requirement=self.simulation_requirement,
                    report_context=ctx
                )
                return result.to_text()
            
            elif tool_name == "panorama_search":
                # 广度搜索 - 获取全貌
                query = parameters.get("query", "")
                include_expired = parameters.get("include_expired", True)
                if isinstance(include_expired, str):
                    include_expired = include_expired.lower() in ['true', '1', 'yes']
                result = self.zep_tools.panorama_search(
                    graph_id=self.graph_id,
                    query=query,
                    include_expired=include_expired
                )
                return result.to_text()
            
            elif tool_name == "quick_search":
                # 简单搜索 - 快速检索
                query = parameters.get("query", "")
                limit = parameters.get("limit", 10)
                if isinstance(limit, str):
                    limit = int(limit)
                result = self.zep_tools.quick_search(
                    graph_id=self.graph_id,
                    query=query,
                    limit=limit
                )
                return result.to_text()
            
            elif tool_name == "interview_agents":
                # 深度采访 - 调用真实的OASIS采访API获取模拟Agent的回答（双平台）
                interview_topic = parameters.get("interview_topic", parameters.get("query", ""))
                max_agents = parameters.get("max_agents", 5)
                if isinstance(max_agents, str):
                    max_agents = int(max_agents)
                max_agents = min(max_agents, 10)
                result = self.zep_tools.interview_agents(
                    simulation_id=self.simulation_id,
                    interview_requirement=interview_topic,
                    simulation_requirement=self.simulation_requirement,
                    max_agents=max_agents
                )
                return result.to_text()
            
            # ========== 向后兼容的旧工具（内部重定向到新工具） ==========
            
            elif tool_name == "search_graph":
                # 重定向到 quick_search
                logger.info("search_graph è stato reindirizzato a quick_search")
                return self._execute_tool("quick_search", parameters, report_context)
            
            elif tool_name == "get_graph_statistics":
                result = self.zep_tools.get_graph_statistics(self.graph_id)
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            elif tool_name == "get_entity_summary":
                entity_name = parameters.get("entity_name", "")
                result = self.zep_tools.get_entity_summary(
                    graph_id=self.graph_id,
                    entity_name=entity_name
                )
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            elif tool_name == "get_simulation_context":
                # 重定向到 insight_forge，因为它更强大
                logger.info("get_simulation_context è stato reindirizzato a insight_forge")
                query = parameters.get("query", self.simulation_requirement)
                return self._execute_tool("insight_forge", {"query": query}, report_context)
            
            elif tool_name == "get_entities_by_type":
                entity_type = parameters.get("entity_type", "")
                nodes = self.zep_tools.get_entities_by_type(
                    graph_id=self.graph_id,
                    entity_type=entity_type
                )
                result = [n.to_dict() for n in nodes]
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            else:
                return f"Strumento sconosciuto: {tool_name}. Utilizzare uno dei seguenti strumenti: insight_forge, panorama_search, quick_search"
                
        except Exception as e:
            logger.error(f"Esecuzione strumento fallita: {tool_name}, errore: {str(e)}")
            return f"Esecuzione strumento fallita: {str(e)}"
    
    # 合法的工具名称集合，用于裸 JSON 兜底解析时校验
    VALID_TOOL_NAMES = {"insight_forge", "panorama_search", "quick_search", "interview_agents"}

    def _parse_tool_calls(self, response: str) -> List[Dict[str, Any]]:
        """
        Analizza la chiamata allo strumento dalla risposta LLM

        Formati supportati (in ordine di priorità):
        1. <tool_call>{"name": "tool_name", "parameters": {...}}</tool_call>
        2. JSON puro (l'intera risposta o una singola riga è un JSON di chiamata allo strumento)
        """
        tool_calls = []

        # 格式1: XML风格（标准格式）
        xml_pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
        for match in re.finditer(xml_pattern, response, re.DOTALL):
            try:
                call_data = json.loads(match.group(1))
                tool_calls.append(call_data)
            except json.JSONDecodeError:
                pass

        if tool_calls:
            return tool_calls

        # 格式2: 兜底 - LLM 直接输出裸 JSON（没包 <tool_call> 标签）
        # 只在格式1未匹配时尝试，避免误匹配正文中的 JSON
        stripped = response.strip()
        if stripped.startswith('{') and stripped.endswith('}'):
            try:
                call_data = json.loads(stripped)
                if self._is_valid_tool_call(call_data):
                    tool_calls.append(call_data)
                    return tool_calls
            except json.JSONDecodeError:
                pass

        # 响应可能包含思考文字 + 裸 JSON，尝试提取最后一个 JSON 对象
        json_pattern = r'(\{"(?:name|tool)"\s*:.*?\})\s*$'
        match = re.search(json_pattern, stripped, re.DOTALL)
        if match:
            try:
                call_data = json.loads(match.group(1))
                if self._is_valid_tool_call(call_data):
                    tool_calls.append(call_data)
            except json.JSONDecodeError:
                pass

        return tool_calls

    def _is_valid_tool_call(self, data: dict) -> bool:
        """Verifica se il JSON analizzato è una chiamata allo strumento valida"""
        # 支持 {"name": ..., "parameters": ...} 和 {"tool": ..., "params": ...} 两种键名
        tool_name = data.get("name") or data.get("tool")
        if tool_name and tool_name in self.VALID_TOOL_NAMES:
            # 统一键名为 name / parameters
            if "tool" in data:
                data["name"] = data.pop("tool")
            if "params" in data and "parameters" not in data:
                data["parameters"] = data.pop("params")
            return True
        return False
    
    def _get_tools_description(self) -> str:
        """Genera il testo di descrizione dello strumento"""
        desc_parts = ["Strumenti disponibili:"]
        for name, tool in self.tools.items():
            params_desc = ", ".join([f"{k}: {v}" for k, v in tool["parameters"].items()])
            desc_parts.append(f"- {name}: {tool['description']}")
            if params_desc:
                desc_parts.append(f"  parametri: {params_desc}")
        return "\n".join(desc_parts)
    
    def plan_outline(
        self, 
        progress_callback: Optional[Callable] = None
    ) -> ReportOutline:
        """
        Pianifica la struttura del report
        
        Utilizza LLM per analizzare l'esigenza di simulazione e pianificare la struttura delle sezioni del report
        
        Args:
            progress_callback: funzione di callback per l'avanzamento
            
        Returns:
            ReportOutline: struttura del report
        """
        logger.info("Avvio della pianificazione della struttura del report...")
        
        if progress_callback:
            progress_callback("planning", 0, "Analisi dell'esigenza di simulazione in corso...")
        
        # 首先获取模拟上下文
        context = self.zep_tools.get_simulation_context(
            graph_id=self.graph_id,
            simulation_requirement=self.simulation_requirement
        )
        
        if progress_callback:
            progress_callback("planning", 30, "Generazione della struttura del report in corso...")
        
        system_prompt = PLAN_SYSTEM_PROMPT
        user_prompt = PLAN_USER_PROMPT_TEMPLATE.format(
            simulation_requirement=self.simulation_requirement,
            total_nodes=context.get('graph_statistics', {}).get('total_nodes', 0),
            total_edges=context.get('graph_statistics', {}).get('total_edges', 0),
            entity_types=list(context.get('graph_statistics', {}).get('entity_types', {}).keys()),
            total_entities=context.get('total_entities', 0),
            related_facts_json=json.dumps(context.get('related_facts', [])[:10], ensure_ascii=False, indent=2),
        )

        try:
            response = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3
            )
            
            if progress_callback:
                progress_callback("planning", 80, "Analisi della struttura in corso...")
            
            # 解析大纲
            sections = []
            for section_data in response.get("sections", []):
                sections.append(ReportSection(
                    title=section_data.get("title", ""),
                    content=""
                ))
            
            outline = ReportOutline(
                title=response.get("title", "Report di analisi della simulazione"),
                summary=response.get("summary", ""),
                sections=sections
            )
            
            if progress_callback:
                progress_callback("planning", 100, "Pianificazione della struttura completata")
            
            logger.info(f"Pianificazione scaletta completata: {len(sections)} capitoli")
            return outline
            
        except Exception as e:
            logger.error(f"Pianificazione della struttura fallita: {str(e)}")
            # 返回默认大纲（3个章节，作为fallback）
            return ReportOutline(
                title="Report di previsione futura",
                summary="Analisi delle tendenze e dei rischi futuri basata sulla simulazione predittiva",
                sections=[
                    ReportSection(title="Scenari di previsione e risultati chiave"),
                    ReportSection(title="Analisi predittiva del comportamento delle folle"),
                    ReportSection(title="Prospettive di tendenza e avvisi di rischio")
                ]
            )
    
    def _generate_section_react(
        self, 
        section: ReportSection,
        outline: ReportOutline,
        previous_sections: List[str],
        progress_callback: Optional[Callable] = None,
        section_index: int = 0
    ) -> str:
        """
        Genera il contenuto di una singola sezione utilizzando la modalità ReACT
        
        Ciclo ReACT:
        1. Thought (Pensiero) - analizza quali informazioni sono necessarie
        2. Action (Azione) - chiama lo strumento per ottenere informazioni
        3. Observation (Osservazione) - analizza i risultati restituiti dallo strumento
        4. Ripeti finché le informazioni sono sufficienti o si raggiunge il numero massimo
        5. Final Answer (Risposta finale) - genera il contenuto della sezione
        
        Args:
            section: la sezione da generare
            outline: la struttura completa
            previous_sections: il contenuto delle sezioni precedenti (per mantenere la coerenza)
            progress_callback: callback di avanzamento
            section_index: indice della sezione (per la registrazione dei log)
            
        Returns:
            contenuto della sezione (formato Markdown)
        """
        logger.info(f"ReACT genera capitolo: {section.title}")
        
        # 记录章节开始日志
        if self.report_logger:
            self.report_logger.log_section_start(section.title, section_index)
        
        system_prompt = SECTION_SYSTEM_PROMPT_TEMPLATE.format(
            report_title=outline.title,
            report_summary=outline.summary,
            simulation_requirement=self.simulation_requirement,
            section_title=section.title,
            tools_description=self._get_tools_description(),
        )

        # 构建用户prompt - 每个已完成章节各传入最大4000字
        if previous_sections:
            previous_parts = []
            for sec in previous_sections:
                # 每个章节最多4000字
                truncated = sec[:4000] + "..." if len(sec) > 4000 else sec
                previous_parts.append(truncated)
            previous_content = "\n\n---\n\n".join(previous_parts)
        else:
            previous_content = "(questa è la prima sezione)"
        
        user_prompt = SECTION_USER_PROMPT_TEMPLATE.format(
            previous_content=previous_content,
            section_title=section.title,
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # ReACT循环
        tool_calls_count = 0
        max_iterations = 5  # 最大迭代轮数
        min_tool_calls = 3  # 最少工具调用次数
        conflict_retries = 0  # 工具调用与Final Answer同时出现的连续冲突次数
        used_tools = set()  # 记录已调用过的工具名
        all_tools = {"insight_forge", "panorama_search", "quick_search", "interview_agents"}

        # 报告上下文，用于InsightForge的子问题生成
        report_context = f"Titolo del capitolo: {section.title}\nRequisiti di simulazione: {self.simulation_requirement}"
        
        for iteration in range(max_iterations):
            if progress_callback:
                progress_callback(
                    "generating", 
                    int((iteration / max_iterations) * 100),
                    f"Ricerca approfondita e scrittura in corso ({tool_calls_count}/{self.MAX_TOOL_CALLS_PER_SECTION})"
                )
            
            # 调用LLM
            response = self.llm.chat(
                messages=messages,
                temperature=0.5,
                max_tokens=4096
            )

            # 检查 LLM 返回是否为 None（API 异常或内容为空）
            if response is None:
                logger.warning(f"Capitolo {section.title} tentativo n. {iteration + 1} iterazioni: LLM ha restituito None")
                # 如果还有迭代次数，添加消息并重试
                if iteration < max_iterations - 1:
                    messages.append({"role": "assistant", "content": "(risposta vuota)"})
                    messages.append({"role": "user", "content": "Continua a generare il contenuto."})
                    continue
                # 最后一次迭代也返回 None，跳出循环进入强制收尾
                break

            logger.debug(f"Risposta LLM: {response[:200]}...")

            # 解析一次，复用结果
            tool_calls = self._parse_tool_calls(response)
            has_tool_calls = bool(tool_calls)
            has_final_answer = "Final Answer:" in response

            # ── 冲突处理：LLM 同时输出了工具调用和 Final Answer ──
            if has_tool_calls and has_final_answer:
                conflict_retries += 1
                logger.warning(
                    f"Capitolo {section.title} tentativo n. {iteration+1} turno: "
                    f"LLM ha emesso contemporaneamente chiamate agli strumenti e Final Answer ({conflict_retries} conflitto)"
                )

                if conflict_retries <= 2:
                    # 前两次：丢弃本次响应，要求 LLM 重新回复
                    messages.append({"role": "assistant", "content": response})
                    messages.append({
                        "role": "user",
                        "content": (
                            "[Errore di formato] Hai incluso contemporaneamente una chiamata a strumento e una Final Answer in un'unica risposta, il che non è consentito.\\n"
                            "In ogni risposta puoi fare solo una delle due seguenti cose:\\n"
                            "- Chiamare uno strumento (output di un blocco <tool_call>, senza scrivere Final Answer)\\n"
                            "- Output del contenuto finale (iniziando con 'Final Answer:', senza includere <tool_call>)\\n"
                            "Rispondi di nuovo, facendo solo una delle due cose."
                        ),
                    })
                    continue
                else:
                    # 第三次：降级处理，截断到第一个工具调用，强制执行
                    logger.warning(
                        f"Capitolo {section.title}: consecutivi {conflict_retries} conflitti,"
                        "Degradato a esecuzione troncata della prima chiamata a strumento"
                    )
                    first_tool_end = response.find('</tool_call>')
                    if first_tool_end != -1:
                        response = response[:first_tool_end + len('</tool_call>')]
                        tool_calls = self._parse_tool_calls(response)
                        has_tool_calls = bool(tool_calls)
                    has_final_answer = False
                    conflict_retries = 0

            # 记录 LLM 响应日志
            if self.report_logger:
                self.report_logger.log_llm_response(
                    section_title=section.title,
                    section_index=section_index,
                    response=response,
                    iteration=iteration + 1,
                    has_tool_calls=has_tool_calls,
                    has_final_answer=has_final_answer
                )

            # ── 情况1：LLM 输出了 Final Answer ──
            if has_final_answer:
                # 工具调用次数不足，拒绝并要求继续调工具
                if tool_calls_count < min_tool_calls:
                    messages.append({"role": "assistant", "content": response})
                    unused_tools = all_tools - used_tools
                    unused_hint = f"(questi strumenti non sono ancora stati usati, si consiglia di utilizzarli: {', '.join(unused_tools)}）" if unused_tools else ""
                    messages.append({
                        "role": "user",
                        "content": REACT_INSUFFICIENT_TOOLS_MSG.format(
                            tool_calls_count=tool_calls_count,
                            min_tool_calls=min_tool_calls,
                            unused_hint=unused_hint,
                        ),
                    })
                    continue

                # 正常结束
                final_answer = response.split("Final Answer:")[-1].strip()
                logger.info(f"Capitolo {section.title} generazione completata (chiamate agli strumenti: {tool_calls_count}volte)")

                if self.report_logger:
                    self.report_logger.log_section_content(
                        section_title=section.title,
                        section_index=section_index,
                        content=final_answer,
                        tool_calls_count=tool_calls_count
                    )
                return final_answer

            # ── 情况2：LLM 尝试调用工具 ──
            if has_tool_calls:
                # 工具额度已耗尽 → 明确告知，要求输出 Final Answer
                if tool_calls_count >= self.MAX_TOOL_CALLS_PER_SECTION:
                    messages.append({"role": "assistant", "content": response})
                    messages.append({
                        "role": "user",
                        "content": REACT_TOOL_LIMIT_MSG.format(
                            tool_calls_count=tool_calls_count,
                            max_tool_calls=self.MAX_TOOL_CALLS_PER_SECTION,
                        ),
                    })
                    continue

                # 只执行第一个工具调用
                call = tool_calls[0]
                if len(tool_calls) > 1:
                    logger.info(f"LLM ha tentato di chiamare {len(tool_calls)} strumenti, ne viene eseguito solo il primo: {call['name']}")

                if self.report_logger:
                    self.report_logger.log_tool_call(
                        section_title=section.title,
                        section_index=section_index,
                        tool_name=call["name"],
                        parameters=call.get("parameters", {}),
                        iteration=iteration + 1
                    )

                result = self._execute_tool(
                    call["name"],
                    call.get("parameters", {}),
                    report_context=report_context
                )

                if self.report_logger:
                    self.report_logger.log_tool_result(
                        section_title=section.title,
                        section_index=section_index,
                        tool_name=call["name"],
                        result=result,
                        iteration=iteration + 1
                    )

                tool_calls_count += 1
                used_tools.add(call['name'])

                # 构建未使用工具提示
                unused_tools = all_tools - used_tools
                unused_hint = ""
                if unused_tools and tool_calls_count < self.MAX_TOOL_CALLS_PER_SECTION:
                    unused_hint = REACT_UNUSED_TOOLS_HINT.format(unused_list="、".join(unused_tools))

                messages.append({"role": "assistant", "content": response})
                messages.append({
                    "role": "user",
                    "content": REACT_OBSERVATION_TEMPLATE.format(
                        tool_name=call["name"],
                        result=result,
                        tool_calls_count=tool_calls_count,
                        max_tool_calls=self.MAX_TOOL_CALLS_PER_SECTION,
                        used_tools_str=", ".join(used_tools),
                        unused_hint=unused_hint,
                    ),
                })
                continue

            # ── 情况3：既没有工具调用，也没有 Final Answer ──
            messages.append({"role": "assistant", "content": response})

            if tool_calls_count < min_tool_calls:
                # 工具调用次数不足，推荐未用过的工具
                unused_tools = all_tools - used_tools
                unused_hint = f"(questi strumenti non sono ancora stati usati, si consiglia di utilizzarli: {', '.join(unused_tools)}）" if unused_tools else ""

                messages.append({
                    "role": "user",
                    "content": REACT_INSUFFICIENT_TOOLS_MSG_ALT.format(
                        tool_calls_count=tool_calls_count,
                        min_tool_calls=min_tool_calls,
                        unused_hint=unused_hint,
                    ),
                })
                continue

            # 工具调用已足够，LLM 输出了内容但没带 "Final Answer:" 前缀
            # 直接将这段内容作为最终答案，不再空转
            logger.info(f"Capitolo {section.title} prefisso 'Final Answer:' non rilevato, output LLM adottato direttamente come contenuto finale (chiamate agli strumenti: {tool_calls_count}volte)")
            final_answer = response.strip()

            if self.report_logger:
                self.report_logger.log_section_content(
                    section_title=section.title,
                    section_index=section_index,
                    content=final_answer,
                    tool_calls_count=tool_calls_count
                )
            return final_answer
        
        # 达到最大迭代次数，强制生成内容
        logger.warning(f"Capitolo {section.title} raggiunto il numero massimo di iterazioni, generazione forzata")
        messages.append({"role": "user", "content": REACT_FORCE_FINAL_MSG})
        
        response = self.llm.chat(
            messages=messages,
            temperature=0.5,
            max_tokens=4096
        )

        # 检查强制收尾时 LLM 返回是否为 None
        if response is None:
            logger.error(f"Capitolo {section.title}Quando si forza la conclusione, LLM restituisce None, utilizzando il messaggio di errore predefinito")
            final_answer = f"(Generazione di questa sezione fallita: LLM ha restituito una risposta vuota, riprova più tardi)"
        elif "Final Answer:" in response:
            final_answer = response.split("Final Answer:")[-1].strip()
        else:
            final_answer = response
        
        # 记录章节内容生成完成日志
        if self.report_logger:
            self.report_logger.log_section_content(
                section_title=section.title,
                section_index=section_index,
                content=final_answer,
                tool_calls_count=tool_calls_count
            )
        
        return final_answer
    
    def generate_report(
        self, 
        progress_callback: Optional[Callable[[str, int, str], None]] = None,
        report_id: Optional[str] = None
    ) -> Report:
        """
        Genera il report completo (output in tempo reale suddiviso per sezioni)
        
        Ogni sezione viene salvata nella cartella immediatamente dopo la generazione, senza attendere il completamento dell'intero report.
        Struttura dei file:
        reports/{report_id}/
            meta.json       - metainformazioni del report
            outline.json    - struttura del report
            progress.json   - avanzamento della generazione
            section_01.md   - sezione 1
            section_02.md   - sezione 2
            ...
            full_report.md  - report completo
        
        Args:
            progress_callback: funzione di callback di avanzamento (stage, progress, message)
            report_id: ID del report (opzionale, se non fornito viene generato automaticamente)
            
        Returns:
            Report: report completo
        """
        import uuid
        
        # 如果没有传入 report_id，则自动生成
        if not report_id:
            report_id = f"report_{uuid.uuid4().hex[:12]}"
        start_time = datetime.now()
        
        report = Report(
            report_id=report_id,
            simulation_id=self.simulation_id,
            graph_id=self.graph_id,
            simulation_requirement=self.simulation_requirement,
            status=ReportStatus.PENDING,
            created_at=datetime.now().isoformat()
        )
        
        # 已完成的章节标题列表（用于进度追踪）
        completed_section_titles = []
        
        try:
            # 初始化：创建报告文件夹并保存初始状态
            ReportManager._ensure_report_folder(report_id)
            
            # 初始化日志记录器（结构化日志 agent_log.jsonl）
            self.report_logger = ReportLogger(report_id)
            self.report_logger.log_start(
                simulation_id=self.simulation_id,
                graph_id=self.graph_id,
                simulation_requirement=self.simulation_requirement
            )
            
            # 初始化控制台日志记录器（console_log.txt）
            self.console_logger = ReportConsoleLogger(report_id)
            
            ReportManager.update_progress(
                report_id, "pending", 0, "Inizializzazione del report...",
                completed_sections=[]
            )
            ReportManager.save_report(report)
            
            # 阶段1: 规划大纲
            report.status = ReportStatus.PLANNING
            ReportManager.update_progress(
                report_id, "planning", 5, "Avvio della pianificazione della struttura del report...",
                completed_sections=[]
            )
            
            # 记录规划开始日志
            self.report_logger.log_planning_start()
            
            if progress_callback:
                progress_callback("planning", 0, "Avvio della pianificazione della struttura del report...")
            
            outline = self.plan_outline(
                progress_callback=lambda stage, prog, msg: 
                    progress_callback(stage, prog // 5, msg) if progress_callback else None
            )
            report.outline = outline
            
            # 记录规划完成日志
            self.report_logger.log_planning_complete(outline.to_dict())
            
            # 保存大纲到文件
            ReportManager.save_outline(report_id, outline)
            ReportManager.update_progress(
                report_id, "planning", 15, f"Pianificazione della struttura completata, totale{len(outline.sections)}capitoli",
                completed_sections=[]
            )
            ReportManager.save_report(report)
            
            logger.info(f"Struttura salvata nel file: {report_id}/outline.json")
            
            # 阶段2: 逐章节生成（分章节保存）
            report.status = ReportStatus.GENERATING
            
            total_sections = len(outline.sections)
            generated_sections = []  # 保存内容用于上下文
            
            for i, section in enumerate(outline.sections):
                section_num = i + 1
                base_progress = 20 + int((i / total_sections) * 70)
                
                # 更新进度
                ReportManager.update_progress(
                    report_id, "generating", base_progress,
                    f"Generazione del capitolo in corso: {section.title} ({section_num}/{total_sections})",
                    current_section=section.title,
                    completed_sections=completed_section_titles
                )
                
                if progress_callback:
                    progress_callback(
                        "generating", 
                        base_progress, 
                        f"Generazione del capitolo in corso: {section.title} ({section_num}/{total_sections})"
                    )
                
                # 生成主章节内容
                section_content = self._generate_section_react(
                    section=section,
                    outline=outline,
                    previous_sections=generated_sections,
                    progress_callback=lambda stage, prog, msg:
                        progress_callback(
                            stage, 
                            base_progress + int(prog * 0.7 / total_sections),
                            msg
                        ) if progress_callback else None,
                    section_index=section_num
                )
                
                section.content = section_content
                generated_sections.append(f"## {section.title}\n\n{section_content}")

                # 保存章节
                ReportManager.save_section(report_id, section_num, section)
                completed_section_titles.append(section.title)

                # 记录章节完成日志
                full_section_content = f"## {section.title}\n\n{section_content}"

                if self.report_logger:
                    self.report_logger.log_section_full_complete(
                        section_title=section.title,
                        section_index=section_num,
                        full_content=full_section_content.strip()
                    )

                logger.info(f"Capitolo salvato: {report_id}/section_{section_num:02d}.md")
                
                # 更新进度
                ReportManager.update_progress(
                    report_id, "generating", 
                    base_progress + int(70 / total_sections),
                    f"Capitolo {section.title} completato",
                    current_section=None,
                    completed_sections=completed_section_titles
                )
            
            # 阶段3: 组装完整报告
            if progress_callback:
                progress_callback("generating", 95, "Assemblaggio del report completo in corso...")
            
            ReportManager.update_progress(
                report_id, "generating", 95, "Assemblaggio del report completo in corso...",
                completed_sections=completed_section_titles
            )
            
            # 使用ReportManager组装完整报告
            report.markdown_content = ReportManager.assemble_full_report(report_id, outline)
            report.status = ReportStatus.COMPLETED
            report.completed_at = datetime.now().isoformat()
            
            # 计算总耗时
            total_time_seconds = (datetime.now() - start_time).total_seconds()
            
            # 记录报告完成日志
            if self.report_logger:
                self.report_logger.log_report_complete(
                    total_sections=total_sections,
                    total_time_seconds=total_time_seconds
                )
            
            # 保存最终报告
            ReportManager.save_report(report)
            ReportManager.update_progress(
                report_id, "completed", 100, "Generazione del report completata",
                completed_sections=completed_section_titles
            )
            
            if progress_callback:
                progress_callback("completed", 100, "Generazione del report completata")
            
            logger.info(f"Generazione del report completata: {report_id}")
            
            # 关闭控制台日志记录器
            if self.console_logger:
                self.console_logger.close()
                self.console_logger = None
            
            return report
            
        except Exception as e:
            logger.error(f"Generazione del report fallita: {str(e)}")
            report.status = ReportStatus.FAILED
            report.error = str(e)
            
            # 记录错误日志
            if self.report_logger:
                self.report_logger.log_error(str(e), "failed")
            
            # 保存失败状态
            try:
                ReportManager.save_report(report)
                ReportManager.update_progress(
                    report_id, "failed", -1, f"Generazione del report fallita: {str(e)}",
                    completed_sections=completed_section_titles
                )
            except Exception:
                pass  # 忽略保存失败的错误
            
            # 关闭控制台日志记录器
            if self.console_logger:
                self.console_logger.close()
                self.console_logger = None
            
            return report
    
    def chat(
        self, 
        message: str,
        chat_history: List[Dict[str, str]] = None
    ) -> Dict[str, Any]:
        """
        Conversa con il Report Agent
        
        Durante la conversazione l'Agent può chiamare autonomamente gli strumenti di ricerca per rispondere alle domande
        
        Args:
            message: messaggio dell'utente
            chat_history: cronologia della conversazione
            
        Returns:
            {
                "response": "risposta dell'Agent",
                "tool_calls": [elenco degli strumenti chiamati],
                "sources": [fonti delle informazioni]
            }
        """
        logger.info(f"Conversazione Report Agent: {message[:50]}...")
        
        chat_history = chat_history or []
        
        # 获取已生成的报告内容
        report_content = ""
        try:
            report = ReportManager.get_report_by_simulation(self.simulation_id)
            if report and report.markdown_content:
                # 限制报告长度，避免上下文过长
                report_content = report.markdown_content[:15000]
                if len(report.markdown_content) > 15000:
                    report_content += "\\n\\n... [contenuto del report troncato] ..."
        except Exception as e:
            logger.warning(f"Recupero del contenuto del report fallito: {e}")
        
        system_prompt = CHAT_SYSTEM_PROMPT_TEMPLATE.format(
            simulation_requirement=self.simulation_requirement,
            report_content=report_content if report_content else "(nessun report disponibile)",
            tools_description=self._get_tools_description(),
        )

        # 构建消息
        messages = [{"role": "system", "content": system_prompt}]
        
        # 添加历史对话
        for h in chat_history[-10:]:  # 限制历史长度
            messages.append(h)
        
        # 添加用户消息
        messages.append({
            "role": "user", 
            "content": message
        })
        
        # ReACT循环（简化版）
        tool_calls_made = []
        max_iterations = 2  # 减少迭代轮数
        
        for iteration in range(max_iterations):
            response = self.llm.chat(
                messages=messages,
                temperature=0.5
            )
            
            # 解析工具调用
            tool_calls = self._parse_tool_calls(response)
            
            if not tool_calls:
                # 没有工具调用，直接返回响应
                clean_response = re.sub(r'<tool_call>.*?</tool_call>', '', response, flags=re.DOTALL)
                clean_response = re.sub(r'\[TOOL_CALL\].*?\)', '', clean_response)
                
                return {
                    "response": clean_response.strip(),
                    "tool_calls": tool_calls_made,
                    "sources": [tc.get("parameters", {}).get("query", "") for tc in tool_calls_made]
                }
            
            # 执行工具调用（限制数量）
            tool_results = []
            for call in tool_calls[:1]:  # 每轮最多执行1次工具调用
                if len(tool_calls_made) >= self.MAX_TOOL_CALLS_PER_CHAT:
                    break
                result = self._execute_tool(call["name"], call.get("parameters", {}))
                tool_results.append({
                    "tool": call["name"],
                    "result": result[:1500]  # 限制结果长度
                })
                tool_calls_made.append(call)
            
            # 将结果添加到消息
            messages.append({"role": "assistant", "content": response})
            observation = "\n".join([f"[{r['tool']}Risultato]\n{r['result']}" for r in tool_results])
            messages.append({
                "role": "user",
                "content": observation + CHAT_OBSERVATION_SUFFIX
            })
        
        # 达到最大迭代，获取最终响应
        final_response = self.llm.chat(
            messages=messages,
            temperature=0.5
        )
        
        # 清理响应
        clean_response = re.sub(r'<tool_call>.*?</tool_call>', '', final_response, flags=re.DOTALL)
        clean_response = re.sub(r'\[TOOL_CALL\].*?\)', '', clean_response)
        
        return {
            "response": clean_response.strip(),
            "tool_calls": tool_calls_made,
            "sources": [tc.get("parameters", {}).get("query", "") for tc in tool_calls_made]
        }


class ReportManager:
    """
    Gestore dei report
    
    Responsabile della memorizzazione persistente e del recupero dei report
    
    Struttura dei file (output suddiviso per sezioni):
    reports/
      {report_id}/
        meta.json          - metainformazioni e stato del report
        outline.json       - struttura del report
        progress.json      - avanzamento della generazione
        section_01.md      - sezione 1
        section_02.md      - sezione 2
        ...
        full_report.md     - report completo
    """
    
    # 报告存储目录
    REPORTS_DIR = os.path.join(Config.UPLOAD_FOLDER, 'reports')
    
    @classmethod
    def _ensure_reports_dir(cls):
        """Assicura che la directory radice dei report esista"""
        os.makedirs(cls.REPORTS_DIR, exist_ok=True)
    
    @classmethod
    def _get_report_folder(cls, report_id: str) -> str:
        """Ottieni il percorso della cartella del report"""
        return os.path.join(cls.REPORTS_DIR, report_id)
    
    @classmethod
    def _ensure_report_folder(cls, report_id: str) -> str:
        """Assicura che la cartella del report esista e restituisci il percorso"""
        folder = cls._get_report_folder(report_id)
        os.makedirs(folder, exist_ok=True)
        return folder
    
    @classmethod
    def _get_report_path(cls, report_id: str) -> str:
        """Ottieni il percorso del file dei metadati del report"""
        return os.path.join(cls._get_report_folder(report_id), "meta.json")
    
    @classmethod
    def _get_report_markdown_path(cls, report_id: str) -> str:
        """Ottieni il percorso del file Markdown del report completo"""
        return os.path.join(cls._get_report_folder(report_id), "full_report.md")
    
    @classmethod
    def _get_outline_path(cls, report_id: str) -> str:
        """Ottieni il percorso del file della struttura"""
        return os.path.join(cls._get_report_folder(report_id), "outline.json")
    
    @classmethod
    def _get_progress_path(cls, report_id: str) -> str:
        """Ottieni il percorso del file di avanzamento"""
        return os.path.join(cls._get_report_folder(report_id), "progress.json")
    
    @classmethod
    def _get_section_path(cls, report_id: str, section_index: int) -> str:
        """Ottieni il percorso del file Markdown della sezione"""
        return os.path.join(cls._get_report_folder(report_id), f"section_{section_index:02d}.md")
    
    @classmethod
    def _get_agent_log_path(cls, report_id: str) -> str:
        """Ottieni il percorso del file di log dell'Agent"""
        return os.path.join(cls._get_report_folder(report_id), "agent_log.jsonl")
    
    @classmethod
    def _get_console_log_path(cls, report_id: str) -> str:
        """Ottieni il percorso del file di log della console"""
        return os.path.join(cls._get_report_folder(report_id), "console_log.txt")
    
    @classmethod
    def get_console_log(cls, report_id: str, from_line: int = 0) -> Dict[str, Any]:
        """
        Ottieni il contenuto del log della console
        
        Questo è il log di output della console durante la generazione del report (INFO, WARNING, ecc.),
        diverso dal log strutturato di agent_log.jsonl.
        
        Args:
            report_id: ID del report
            from_line: Riga da cui iniziare la lettura (per l'acquisizione incrementale, 0 indica l'inizio)
            
        Returns:
            {
                "logs": [elenco delle righe di log],
                "total_lines": numero totale di righe,
                "from_line": numero della riga iniziale,
                "has_more": indica se ci sono altri log
            }
        """
        log_path = cls._get_console_log_path(report_id)
        
        if not os.path.exists(log_path):
            return {
                "logs": [],
                "total_lines": 0,
                "from_line": 0,
                "has_more": False
            }
        
        logs = []
        total_lines = 0
        
        with open(log_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                total_lines = i + 1
                if i >= from_line:
                    # 保留原始日志行，去掉末尾换行符
                    logs.append(line.rstrip('\n\r'))
        
        return {
            "logs": logs,
            "total_lines": total_lines,
            "from_line": from_line,
            "has_more": False  # 已读取到末尾
        }
    
    @classmethod
    def get_console_log_stream(cls, report_id: str) -> List[str]:
        """
        Ottieni il log completo della console (acquisizione completa in una sola volta)
        
        Args:
            report_id: ID del report
            
        Returns:
            Elenco delle righe di log
        """
        result = cls.get_console_log(report_id, from_line=0)
        return result["logs"]
    
    @classmethod
    def get_agent_log(cls, report_id: str, from_line: int = 0) -> Dict[str, Any]:
        """
        Ottieni il contenuto del log dell'Agent
        
        Args:
            report_id: ID del report
            from_line: Riga da cui iniziare la lettura (per l'acquisizione incrementale, 0 indica l'inizio)
            
        Returns:
            {
                "logs": [elenco delle voci di log],
                "total_lines": numero totale di righe,
                "from_line": numero della riga iniziale,
                "has_more": indica se ci sono altri log
            }
        """
        log_path = cls._get_agent_log_path(report_id)
        
        if not os.path.exists(log_path):
            return {
                "logs": [],
                "total_lines": 0,
                "from_line": 0,
                "has_more": False
            }
        
        logs = []
        total_lines = 0
        
        with open(log_path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                total_lines = i + 1
                if i >= from_line:
                    try:
                        log_entry = json.loads(line.strip())
                        logs.append(log_entry)
                    except json.JSONDecodeError:
                        # 跳过解析失败的行
                        continue
        
        return {
            "logs": logs,
            "total_lines": total_lines,
            "from_line": from_line,
            "has_more": False  # 已读取到末尾
        }
    
    @classmethod
    def get_agent_log_stream(cls, report_id: str) -> List[Dict[str, Any]]:
        """
        Ottieni il log completo dell'Agent (per l'acquisizione completa in una sola volta)
        
        Args:
            report_id: ID del report
            
        Returns:
            Elenco delle voci di log
        """
        result = cls.get_agent_log(report_id, from_line=0)
        return result["logs"]
    
    @classmethod
    def save_outline(cls, report_id: str, outline: ReportOutline) -> None:
        """
        Salva la struttura del report
        
        Da chiamare immediatamente dopo il completamento della fase di pianificazione
        """
        cls._ensure_report_folder(report_id)
        
        with open(cls._get_outline_path(report_id), 'w', encoding='utf-8') as f:
            json.dump(outline.to_dict(), f, ensure_ascii=False, indent=2)
        
        logger.info(f"Struttura salvata: {report_id}")
    
    @classmethod
    def save_section(
        cls,
        report_id: str,
        section_index: int,
        section: ReportSection
    ) -> str:
        """
        Salva una singola sezione

        Da chiamare immediatamente dopo il completamento della generazione di ogni sezione, per realizzare l'output per sezioni

        Args:
            report_id: ID del report
            section_index: indice della sezione (a partire da 1)
            section: oggetto della sezione

        Returns:
            Percorso del file salvato
        """
        cls._ensure_report_folder(report_id)

        # 构建章节Markdown内容 - 清理可能存在的重复标题
        cleaned_content = cls._clean_section_content(section.content, section.title)
        md_content = f"## {section.title}\n\n"
        if cleaned_content:
            md_content += f"{cleaned_content}\n\n"

        # 保存文件
        file_suffix = f"section_{section_index:02d}.md"
        file_path = os.path.join(cls._get_report_folder(report_id), file_suffix)
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(md_content)

        logger.info(f"Capitolo salvato: {report_id}/{file_suffix}")
        return file_path
    
    @classmethod
    def _clean_section_content(cls, content: str, section_title: str) -> str:
        """
        Pulisci il contenuto della sezione
        
        1. Rimuovi le righe di titolo Markdown all'inizio del contenuto che duplicano il titolo della sezione
        2. Converti tutti i titoli di livello ### e inferiore in testo in grassetto
        
        Args:
            content: contenuto originale
            section_title: titolo della sezione
            
        Returns:
            Contenuto pulito
        """
        import re
        
        if not content:
            return content
        
        content = content.strip()
        lines = content.split('\n')
        cleaned_lines = []
        skip_next_empty = False
        
        for i, line in enumerate(lines):
            stripped = line.strip()
            
            # 检查是否是Markdown标题行
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', stripped)
            
            if heading_match:
                level = len(heading_match.group(1))
                title_text = heading_match.group(2).strip()
                
                # 检查是否是与章节标题重复的标题（跳过前5行内的重复）
                if i < 5:
                    if title_text == section_title or title_text.replace(' ', '') == section_title.replace(' ', ''):
                        skip_next_empty = True
                        continue
                
                # 将所有级别的标题（#, ##, ###, ####等）转换为粗体
                # 因为章节标题由系统添加，内容中不应有任何标题
                cleaned_lines.append(f"**{title_text}**")
                cleaned_lines.append("")  # 添加空行
                continue
            
            # 如果上一行是被跳过的标题，且当前行为空，也跳过
            if skip_next_empty and stripped == '':
                skip_next_empty = False
                continue
            
            skip_next_empty = False
            cleaned_lines.append(line)
        
        # 移除开头的空行
        while cleaned_lines and cleaned_lines[0].strip() == '':
            cleaned_lines.pop(0)
        
        # 移除开头的分隔线
        while cleaned_lines and cleaned_lines[0].strip() in ['---', '***', '___']:
            cleaned_lines.pop(0)
            # 同时移除分隔线后的空行
            while cleaned_lines and cleaned_lines[0].strip() == '':
                cleaned_lines.pop(0)
        
        return '\n'.join(cleaned_lines)
    
    @classmethod
    def update_progress(
        cls, 
        report_id: str, 
        status: str, 
        progress: int, 
        message: str,
        current_section: str = None,
        completed_sections: List[str] = None
    ) -> None:
        """
        Aggiorna l'avanzamento della generazione del report
        
        Il frontend può ottenere l'avanzamento in tempo reale leggendo progress.json
        """
        cls._ensure_report_folder(report_id)
        
        progress_data = {
            "status": status,
            "progress": progress,
            "message": message,
            "current_section": current_section,
            "completed_sections": completed_sections or [],
            "updated_at": datetime.now().isoformat()
        }
        
        with open(cls._get_progress_path(report_id), 'w', encoding='utf-8') as f:
            json.dump(progress_data, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def get_progress(cls, report_id: str) -> Optional[Dict[str, Any]]:
        """Ottieni l'avanzamento della generazione del report"""
        path = cls._get_progress_path(report_id)
        
        if not os.path.exists(path):
            return None
        
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @classmethod
    def get_generated_sections(cls, report_id: str) -> List[Dict[str, Any]]:
        """
        Ottieni l'elenco delle sezioni generate
        
        Restituisce le informazioni su tutti i file delle sezioni salvate
        """
        folder = cls._get_report_folder(report_id)
        
        if not os.path.exists(folder):
            return []
        
        sections = []
        for filename in sorted(os.listdir(folder)):
            if filename.startswith('section_') and filename.endswith('.md'):
                file_path = os.path.join(folder, filename)
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()

                # 从文件名解析章节索引
                parts = filename.replace('.md', '').split('_')
                section_index = int(parts[1])

                sections.append({
                    "filename": filename,
                    "section_index": section_index,
                    "content": content
                })

        return sections
    
    @classmethod
    def assemble_full_report(cls, report_id: str, outline: ReportOutline) -> str:
        """
        Assembla il report completo
        
        Assembla il report completo dai file delle sezioni salvate ed esegui la pulizia dei titoli
        """
        folder = cls._get_report_folder(report_id)
        
        # 构建报告头部
        md_content = f"# {outline.title}\n\n"
        md_content += f"> {outline.summary}\n\n"
        md_content += f"---\n\n"
        
        # 按顺序读取所有章节文件
        sections = cls.get_generated_sections(report_id)
        for section_info in sections:
            md_content += section_info["content"]
        
        # 后处理：清理整个报告的标题问题
        md_content = cls._post_process_report(md_content, outline)
        
        # 保存完整报告
        full_path = cls._get_report_markdown_path(report_id)
        with open(full_path, 'w', encoding='utf-8') as f:
            f.write(md_content)
        
        logger.info(f"Report completo assemblato: {report_id}")
        return md_content
    
    @classmethod
    def _post_process_report(cls, content: str, outline: ReportOutline) -> str:
        """
        Contenuto del report di post-elaborazione
        
        1. Rimuovi i titoli duplicati
        2. Mantieni il titolo principale del report (#) e i titoli delle sezioni (##), rimuovi i titoli di altri livelli (###, ####, ecc.)
        3. Pulisci le righe vuote in eccesso e le linee di separazione
        
        Args:
            content: Contenuto originale del report
            outline: Schema del report
            
        Returns:
            Contenuto elaborato
        """
        import re
        
        lines = content.split('\n')
        processed_lines = []
        prev_was_heading = False
        
        # 收集大纲中的所有章节标题
        section_titles = set()
        for section in outline.sections:
            section_titles.add(section.title)
        
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            
            # 检查是否是标题行
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', stripped)
            
            if heading_match:
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                
                # 检查是否是重复标题（在连续5行内出现相同内容的标题）
                is_duplicate = False
                for j in range(max(0, len(processed_lines) - 5), len(processed_lines)):
                    prev_line = processed_lines[j].strip()
                    prev_match = re.match(r'^(#{1,6})\s+(.+)$', prev_line)
                    if prev_match:
                        prev_title = prev_match.group(2).strip()
                        if prev_title == title:
                            is_duplicate = True
                            break
                
                if is_duplicate:
                    # 跳过重复标题及其后的空行
                    i += 1
                    while i < len(lines) and lines[i].strip() == '':
                        i += 1
                    continue
                
                # 标题层级处理：
                # - # (level=1) 只保留报告主标题
                # - ## (level=2) 保留章节标题
                # - ### 及以下 (level>=3) 转换为粗体文本
                
                if level == 1:
                    if title == outline.title:
                        # 保留报告主标题
                        processed_lines.append(line)
                        prev_was_heading = True
                    elif title in section_titles:
                        # 章节标题错误使用了#，修正为##
                        processed_lines.append(f"## {title}")
                        prev_was_heading = True
                    else:
                        # 其他一级标题转为粗体
                        processed_lines.append(f"**{title}**")
                        processed_lines.append("")
                        prev_was_heading = False
                elif level == 2:
                    if title in section_titles or title == outline.title:
                        # 保留章节标题
                        processed_lines.append(line)
                        prev_was_heading = True
                    else:
                        # 非章节的二级标题转为粗体
                        processed_lines.append(f"**{title}**")
                        processed_lines.append("")
                        prev_was_heading = False
                else:
                    # ### 及以下级别的标题转换为粗体文本
                    processed_lines.append(f"**{title}**")
                    processed_lines.append("")
                    prev_was_heading = False
                
                i += 1
                continue
            
            elif stripped == '---' and prev_was_heading:
                # 跳过标题后紧跟的分隔线
                i += 1
                continue
            
            elif stripped == '' and prev_was_heading:
                # 标题后只保留一个空行
                if processed_lines and processed_lines[-1].strip() != '':
                    processed_lines.append(line)
                prev_was_heading = False
            
            else:
                processed_lines.append(line)
                prev_was_heading = False
            
            i += 1
        
        # 清理连续的多个空行（保留最多2个）
        result_lines = []
        empty_count = 0
        for line in processed_lines:
            if line.strip() == '':
                empty_count += 1
                if empty_count <= 2:
                    result_lines.append(line)
            else:
                empty_count = 0
                result_lines.append(line)
        
        return '\n'.join(result_lines)
    
    @classmethod
    def save_report(cls, report: Report) -> None:
        """Salva i metadati del report e il report completo"""
        cls._ensure_report_folder(report.report_id)
        
        # 保存元信息JSON
        with open(cls._get_report_path(report.report_id), 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        
        # 保存大纲
        if report.outline:
            cls.save_outline(report.report_id, report.outline)
        
        # 保存完整Markdown报告
        if report.markdown_content:
            with open(cls._get_report_markdown_path(report.report_id), 'w', encoding='utf-8') as f:
                f.write(report.markdown_content)
        
        logger.info(f"Report salvato: {report.report_id}")
    
    @classmethod
    def get_report(cls, report_id: str) -> Optional[Report]:
        """Ottieni il report"""
        path = cls._get_report_path(report_id)
        
        if not os.path.exists(path):
            # 兼容旧格式：检查直接存储在reports目录下的文件
            old_path = os.path.join(cls.REPORTS_DIR, f"{report_id}.json")
            if os.path.exists(old_path):
                path = old_path
            else:
                return None
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 重建Report对象
        outline = None
        if data.get('outline'):
            outline_data = data['outline']
            sections = []
            for s in outline_data.get('sections', []):
                sections.append(ReportSection(
                    title=s['title'],
                    content=s.get('content', '')
                ))
            outline = ReportOutline(
                title=outline_data['title'],
                summary=outline_data['summary'],
                sections=sections
            )
        
        # 如果markdown_content为空，尝试从full_report.md读取
        markdown_content = data.get('markdown_content', '')
        if not markdown_content:
            full_report_path = cls._get_report_markdown_path(report_id)
            if os.path.exists(full_report_path):
                with open(full_report_path, 'r', encoding='utf-8') as f:
                    markdown_content = f.read()
        
        return Report(
            report_id=data['report_id'],
            simulation_id=data['simulation_id'],
            graph_id=data['graph_id'],
            simulation_requirement=data['simulation_requirement'],
            status=ReportStatus(data['status']),
            outline=outline,
            markdown_content=markdown_content,
            created_at=data.get('created_at', ''),
            completed_at=data.get('completed_at', ''),
            error=data.get('error')
        )
    
    @classmethod
    def get_report_by_simulation(cls, simulation_id: str) -> Optional[Report]:
        """Ottieni il report in base all'ID di simulazione"""
        cls._ensure_reports_dir()
        
        for item in os.listdir(cls.REPORTS_DIR):
            item_path = os.path.join(cls.REPORTS_DIR, item)
            # 新格式：文件夹
            if os.path.isdir(item_path):
                report = cls.get_report(item)
                if report and report.simulation_id == simulation_id:
                    return report
            # 兼容旧格式：JSON文件
            elif item.endswith('.json'):
                report_id = item[:-5]
                report = cls.get_report(report_id)
                if report and report.simulation_id == simulation_id:
                    return report
        
        return None
    
    @classmethod
    def list_reports(cls, simulation_id: Optional[str] = None, limit: int = 50) -> List[Report]:
        """Elenca i report"""
        cls._ensure_reports_dir()
        
        reports = []
        for item in os.listdir(cls.REPORTS_DIR):
            item_path = os.path.join(cls.REPORTS_DIR, item)
            # 新格式：文件夹
            if os.path.isdir(item_path):
                report = cls.get_report(item)
                if report:
                    if simulation_id is None or report.simulation_id == simulation_id:
                        reports.append(report)
            # 兼容旧格式：JSON文件
            elif item.endswith('.json'):
                report_id = item[:-5]
                report = cls.get_report(report_id)
                if report:
                    if simulation_id is None or report.simulation_id == simulation_id:
                        reports.append(report)
        
        # 按创建时间倒序
        reports.sort(key=lambda r: r.created_at, reverse=True)
        
        return reports[:limit]
    
    @classmethod
    def delete_report(cls, report_id: str) -> bool:
        """Elimina il report (l'intera cartella)"""
        import shutil
        
        folder_path = cls._get_report_folder(report_id)
        
        # 新格式：删除整个文件夹
        if os.path.exists(folder_path) and os.path.isdir(folder_path):
            shutil.rmtree(folder_path)
            logger.info(f"Cartella del report eliminata: {report_id}")
            return True
        
        # 兼容旧格式：删除单独的文件
        deleted = False
        old_json_path = os.path.join(cls.REPORTS_DIR, f"{report_id}.json")
        old_md_path = os.path.join(cls.REPORTS_DIR, f"{report_id}.md")
        
        if os.path.exists(old_json_path):
            os.remove(old_json_path)
            deleted = True
        if os.path.exists(old_md_path):
            os.remove(old_md_path)
            deleted = True
        
        return deleted
