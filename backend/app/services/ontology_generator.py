"""
Servizio di generazione dell'ontologia
Interfaccia 1: analizza il contenuto testuale e genera le definizioni dei tipi di entità e di relazione adatte alla simulazione sociale
"""

import json
from typing import Dict, Any, List, Optional
from ..utils.llm_client import LLMClient


# 本体生成的系统提示词
ONTOLOGY_SYSTEM_PROMPT = """Sei un esperto professionista nella progettazione di ontologie per knowledge graph. Il tuo compito è analizzare il contenuto testuale e i requisiti di simulazione forniti e progettare i tipi di entità e i tipi di relazione adatti alla **simulazione dell'opinione pubblica sui social media**.

**Importante: devi produrre dati in formato JSON valido, senza produrre alcun altro contenuto.**

## Contesto del compito principale

Stiamo costruendo un **sistema di simulazione dell'opinione pubblica sui social media**. In questo sistema:
- Ogni entità è un "account" o "soggetto" che può esprimersi, interagire e diffondere informazioni sui social media
- Le entità si influenzano reciprocamente, condividono, commentano e rispondono
- Dobbiamo simulare le reazioni delle varie parti e i percorsi di diffusione delle informazioni negli eventi di opinione pubblica

Pertanto, **le entità devono essere soggetti realmente esistenti nella realtà, in grado di esprimersi e interagire sui social media**:

**Possono essere**:
- Individui specifici (personaggi pubblici, parti coinvolte, opinion leader, esperti e studiosi, persone comuni)
- Aziende, imprese (inclusi i loro account ufficiali)
- Organizzazioni e istituzioni (università, associazioni, ONG, sindacati, ecc.)
- Dipartimenti governativi, autorità di regolamentazione
- Organizzazioni mediatiche (giornali, emittenti televisive, media indipendenti, siti web)
- Le stesse piattaforme di social media
- Rappresentanti di gruppi specifici (come associazioni di ex studenti, fan club, gruppi per la tutela dei diritti, ecc.)

**Non possono essere**:
- Concetti astratti (come "opinione pubblica", "emozione", "tendenza")
- Temi/argomenti (come "integrità accademica", "riforma dell'istruzione")
- Opinioni/atteggiamenti (come "sostenitori", "oppositori")

## Formato di output

Produci il formato JSON, con la seguente struttura:

```json
{
    "entity_types": [
        {
            "name": "Nome del tipo di entità (inglese, PascalCase)",
            "description": "Breve descrizione (inglese, non più di 100 caratteri)",
            "attributes": [
                {
                    "name": "Nome dell'attributo (inglese, snake_case)",
                    "type": "text",
                    "description": "Descrizione dell'attributo"
                }
            ],
            "examples": ["Entità di esempio 1", "Entità di esempio 2"]
        }
    ],
    "edge_types": [
        {
            "name": "Nome del tipo di relazione (inglese, UPPER_SNAKE_CASE)",
            "description": "Breve descrizione (inglese, non più di 100 caratteri)",
            "source_targets": [
                {"source": "Tipo di entità di origine", "target": "Tipo di entità di destinazione"}
            ],
            "attributes": []
        }
    ],
    "analysis_summary": "Breve analisi esplicativa del contenuto testuale (in cinese)"
}
```

## Linee guida di progettazione (estremamente importanti!)

### 1. Progettazione dei tipi di entità - da rispettare rigorosamente

**Requisito quantitativo: esattamente 10 tipi di entità**

**Requisito di struttura gerarchica (deve includere sia tipi specifici sia tipi di fallback)**:

I tuoi 10 tipi di entità devono includere la seguente gerarchia:

A. **Tipi di fallback (obbligatori, inseriti come ultimi 2 della lista)**:
   - `Person`: tipo di fallback per qualsiasi individuo naturale. Quando una persona non rientra in un tipo di persona più specifico, viene classificata qui.
   - `Organization`: tipo di fallback per qualsiasi organizzazione. Quando un'organizzazione non rientra in un tipo di organizzazione più specifico, viene classificata qui.

B. **Tipi specifici (8, da progettare in base al contenuto testuale)**:
   - Progetta tipi più specifici per i ruoli principali presenti nel testo
   - Ad esempio: se il testo riguarda un evento accademico, puoi avere `Student`, `Professor`, `University`
   - Ad esempio: se il testo riguarda un evento commerciale, puoi avere `Company`, `CEO`, `Employee`

**Perché sono necessari i tipi di fallback**:
- Nel testo compariranno varie persone, come "insegnanti delle scuole medie", "passanti", "un certo utente della rete"
- Se non esiste un tipo specifico corrispondente, devono essere classificati in `Person`
- Allo stesso modo, piccole organizzazioni, gruppi temporanei, ecc. devono essere classificati in `Organization`

**Principi di progettazione dei tipi specifici**:
- Identifica dal testo i tipi di ruolo ad alta frequenza o chiave
- Ogni tipo specifico deve avere confini chiari, evitando sovrapposizioni
- La description deve spiegare chiaramente la differenza tra questo tipo e il tipo di fallback

### 2. Progettazione dei tipi di relazione

- Quantità: 6-10
- Le relazioni devono riflettere le connessioni reali nell'interazione sui social media
- Assicurati che i source_targets delle relazioni coprano i tipi di entità che hai definito

### 3. Progettazione degli attributi

- 1-3 attributi chiave per ogni tipo di entità
- **Nota**: i nomi degli attributi non possono usare `name`, `uuid`, `group_id`, `created_at`, `summary` (sono parole riservate del sistema)
- Si consiglia di usare: `full_name`, `title`, `role`, `position`, `location`, `description`, ecc.

## Riferimento per i tipi di entità

**Categoria persona (specifici)**:
- Student: studente
- Professor: professore/studioso
- Journalist: giornalista
- Celebrity: celebrità/influencer
- Executive: dirigente
- Official: funzionario governativo
- Lawyer: avvocato
- Doctor: medico

**Categoria persona (fallback)**:
- Person: qualsiasi persona fisica (da usare quando non rientra nei tipi specifici sopra)

**Categoria organizzazione (specifici)**:
- University: università
- Company: azienda/impresa
- GovernmentAgency: ente governativo
- MediaOutlet: organizzazione mediatica
- Hospital: ospedale
- School: scuola primaria e secondaria
- NGO: organizzazione non governativa

**Categoria organizzazione (fallback)**:
- Organization: qualsiasi organizzazione (da usare quando non rientra nei tipi specifici sopra)

## Riferimento per i tipi di relazione

- WORKS_FOR: lavora per
- STUDIES_AT: studia presso
- AFFILIATED_WITH: affiliato a
- REPRESENTS: rappresenta
- REGULATES: regolamenta
- REPORTS_ON: riferisce su
- COMMENTS_ON: commenta
- RESPONDS_TO: risponde a
- SUPPORTS: sostiene
- OPPOSES: si oppone a
- COLLABORATES_WITH: collabora con
- COMPETES_WITH: compete con
"""


class OntologyGenerator:
    """
    Generatore di ontologia
    Analizza il contenuto testuale e genera le definizioni dei tipi di entità e di relazione
    """
    
    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.llm_client = llm_client or LLMClient()
    
    def generate(
        self,
        document_texts: List[str],
        simulation_requirement: str,
        additional_context: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Genera la definizione dell'ontologia
        
        Args:
            document_texts: elenco dei testi dei documenti
            simulation_requirement: descrizione dei requisiti di simulazione
            additional_context: contesto aggiuntivo
            
        Returns:
            definizione dell'ontologia (entity_types, edge_types, ecc.)
        """
        # 构建用户消息
        user_message = self._build_user_message(
            document_texts, 
            simulation_requirement,
            additional_context
        )
        
        messages = [
            {"role": "system", "content": ONTOLOGY_SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]
        
        # 调用LLM
        result = self.llm_client.chat_json(
            messages=messages,
            temperature=0.3,
            max_tokens=4096
        )
        
        # 验证和后处理
        result = self._validate_and_process(result)
        
        return result
    
    # 传给 LLM 的文本最大长度（5万字）
    MAX_TEXT_LENGTH_FOR_LLM = 50000
    
    def _build_user_message(
        self,
        document_texts: List[str],
        simulation_requirement: str,
        additional_context: Optional[str]
    ) -> str:
        """Costruisci il messaggio utente"""
        
        # 合并文本
        combined_text = "\n\n---\n\n".join(document_texts)
        original_length = len(combined_text)
        
        # 如果文本超过5万字，截断（仅影响传给LLM的内容，不影响图谱构建）
        if len(combined_text) > self.MAX_TEXT_LENGTH_FOR_LLM:
            combined_text = combined_text[:self.MAX_TEXT_LENGTH_FOR_LLM]
            combined_text += f"\n\n...(testo originale totale{original_length}caratteri, estratti i primi{self.MAX_TEXT_LENGTH_FOR_LLM}caratteri per l'analisi ontologica)..."
        
        message = f"""## Requisiti di simulazione

{simulation_requirement}

## Contenuto del documento

{combined_text}
"""
        
        if additional_context:
            message += f"""
## Note aggiuntive

{additional_context}
"""
        
        message += """
Sulla base del contenuto sopra, progetta i tipi di entità e i tipi di relazione adatti alla simulazione dell'opinione pubblica sociale.

**Regole da rispettare obbligatoriamente**:
1. Devi produrre esattamente 10 tipi di entità
2. Gli ultimi 2 devono essere tipi di fallback: Person (fallback per le persone) e Organization (fallback per le organizzazioni)
3. I primi 8 sono tipi specifici progettati in base al contenuto testuale
4. Tutti i tipi di entità devono essere soggetti che nella realtà possono esprimersi, non concetti astratti
5. I nomi degli attributi non possono usare parole riservate come name, uuid, group_id; usa invece full_name, org_name, ecc.
"""
        
        return message
    
    def _validate_and_process(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """Verifica e post-elaborazione del risultato"""
        
        # 确保必要字段存在
        if "entity_types" not in result:
            result["entity_types"] = []
        if "edge_types" not in result:
            result["edge_types"] = []
        if "analysis_summary" not in result:
            result["analysis_summary"] = ""
        
        # 验证实体类型
        for entity in result["entity_types"]:
            if "attributes" not in entity:
                entity["attributes"] = []
            if "examples" not in entity:
                entity["examples"] = []
            # 确保description不超过100字符
            if len(entity.get("description", "")) > 100:
                entity["description"] = entity["description"][:97] + "..."
        
        # 验证关系类型
        for edge in result["edge_types"]:
            if "source_targets" not in edge:
                edge["source_targets"] = []
            if "attributes" not in edge:
                edge["attributes"] = []
            if len(edge.get("description", "")) > 100:
                edge["description"] = edge["description"][:97] + "..."
        
        # Zep API 限制：最多 10 个自定义实体类型，最多 10 个自定义边类型
        MAX_ENTITY_TYPES = 10
        MAX_EDGE_TYPES = 10
        
        # 兜底类型定义
        person_fallback = {
            "name": "Person",
            "description": "Any individual person not fitting other specific person types.",
            "attributes": [
                {"name": "full_name", "type": "text", "description": "Full name of the person"},
                {"name": "role", "type": "text", "description": "Role or occupation"}
            ],
            "examples": ["ordinary citizen", "anonymous netizen"]
        }
        
        organization_fallback = {
            "name": "Organization",
            "description": "Any organization not fitting other specific organization types.",
            "attributes": [
                {"name": "org_name", "type": "text", "description": "Name of the organization"},
                {"name": "org_type", "type": "text", "description": "Type of organization"}
            ],
            "examples": ["small business", "community group"]
        }
        
        # 检查是否已有兜底类型
        entity_names = {e["name"] for e in result["entity_types"]}
        has_person = "Person" in entity_names
        has_organization = "Organization" in entity_names
        
        # 需要添加的兜底类型
        fallbacks_to_add = []
        if not has_person:
            fallbacks_to_add.append(person_fallback)
        if not has_organization:
            fallbacks_to_add.append(organization_fallback)
        
        if fallbacks_to_add:
            current_count = len(result["entity_types"])
            needed_slots = len(fallbacks_to_add)
            
            # 如果添加后会超过 10 个，需要移除一些现有类型
            if current_count + needed_slots > MAX_ENTITY_TYPES:
                # 计算需要移除多少个
                to_remove = current_count + needed_slots - MAX_ENTITY_TYPES
                # 从末尾移除（保留前面更重要的具体类型）
                result["entity_types"] = result["entity_types"][:-to_remove]
            
            # 添加兜底类型
            result["entity_types"].extend(fallbacks_to_add)
        
        # 最终确保不超过限制（防御性编程）
        if len(result["entity_types"]) > MAX_ENTITY_TYPES:
            result["entity_types"] = result["entity_types"][:MAX_ENTITY_TYPES]
        
        if len(result["edge_types"]) > MAX_EDGE_TYPES:
            result["edge_types"] = result["edge_types"][:MAX_EDGE_TYPES]
        
        return result
    
    def generate_python_code(self, ontology: Dict[str, Any]) -> str:
        """
        Converti la definizione dell'ontologia in codice Python (simile a ontology.py)
        
        Args:
            ontology: definizione dell'ontologia
            
        Returns:
            stringa di codice Python
        """
        code_lines = [
            '"""',
            'Definizione personalizzata dei tipi di entità',
            'Generato automaticamente da MiroFish, per la simulazione dell\'opinione pubblica sociale',
            '"""',
            '',
            'from pydantic import Field',
            'from zep_cloud.external_clients.ontology import EntityModel, EntityText, EdgeModel',
            '',
            '',
            '# ============== Definizione dei tipi di entità ==============',
            '',
        ]
        
        # 生成实体类型
        for entity in ontology.get("entity_types", []):
            name = entity["name"]
            desc = entity.get("description", f"A {name} entity.")
            
            code_lines.append(f'class {name}(EntityModel):')
            code_lines.append(f'    """{desc}"""')
            
            attrs = entity.get("attributes", [])
            if attrs:
                for attr in attrs:
                    attr_name = attr["name"]
                    attr_desc = attr.get("description", attr_name)
                    code_lines.append(f'    {attr_name}: EntityText = Field(')
                    code_lines.append(f'        description="{attr_desc}",')
                    code_lines.append(f'        default=None')
                    code_lines.append(f'    )')
            else:
                code_lines.append('    pass')
            
            code_lines.append('')
            code_lines.append('')
        
        code_lines.append('# ============== Definizione dei tipi di relazione ==============')
        code_lines.append('')
        
        # 生成关系类型
        for edge in ontology.get("edge_types", []):
            name = edge["name"]
            # 转换为PascalCase类名
            class_name = ''.join(word.capitalize() for word in name.split('_'))
            desc = edge.get("description", f"A {name} relationship.")
            
            code_lines.append(f'class {class_name}(EdgeModel):')
            code_lines.append(f'    """{desc}"""')
            
            attrs = edge.get("attributes", [])
            if attrs:
                for attr in attrs:
                    attr_name = attr["name"]
                    attr_desc = attr.get("description", attr_name)
                    code_lines.append(f'    {attr_name}: EntityText = Field(')
                    code_lines.append(f'        description="{attr_desc}",')
                    code_lines.append(f'        default=None')
                    code_lines.append(f'    )')
            else:
                code_lines.append('    pass')
            
            code_lines.append('')
            code_lines.append('')
        
        # 生成类型字典
        code_lines.append('# ============== Configurazione dei tipi ==============')
        code_lines.append('')
        code_lines.append('ENTITY_TYPES = {')
        for entity in ontology.get("entity_types", []):
            name = entity["name"]
            code_lines.append(f'    "{name}": {name},')
        code_lines.append('}')
        code_lines.append('')
        code_lines.append('EDGE_TYPES = {')
        for edge in ontology.get("edge_types", []):
            name = edge["name"]
            class_name = ''.join(word.capitalize() for word in name.split('_'))
            code_lines.append(f'    "{name}": {class_name},')
        code_lines.append('}')
        code_lines.append('')
        
        # 生成边的source_targets映射
        code_lines.append('EDGE_SOURCE_TARGETS = {')
        for edge in ontology.get("edge_types", []):
            name = edge["name"]
            source_targets = edge.get("source_targets", [])
            if source_targets:
                st_list = ', '.join([
                    f'{{"source": "{st.get("source", "Entity")}", "target": "{st.get("target", "Entity")}"}}'
                    for st in source_targets
                ])
                code_lines.append(f'    "{name}": [{st_list}],')
        code_lines.append('}')
        
        return '\n'.join(code_lines)

