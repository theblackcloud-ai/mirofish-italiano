"""
Servizio di strumenti di ricerca Zep
Incapsula strumenti come ricerca nel grafo, lettura dei nodi e interrogazione degli archi, per l'uso da parte del Report Agent

Strumenti di ricerca principali (ottimizzati):
1. InsightForge (Ricerca approfondita) - La più potente ricerca ibrida, genera automaticamente sotto-domande e ricerca multi-dimensionale
2. PanoramaSearch (Ricerca ampia) - Ottiene una visione d'insieme, inclusi i contenuti scaduti
3. QuickSearch (Ricerca semplice) - Ricerca rapida
"""

import time
import json
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field

from zep_cloud.client import Zep

from ..config import Config
from ..utils.logger import get_logger
from ..utils.llm_client import LLMClient
from ..utils.zep_paging import fetch_all_nodes, fetch_all_edges

logger = get_logger('mirofish.zep_tools')


@dataclass
class SearchResult:
    """Risultati della ricerca"""
    facts: List[str]
    edges: List[Dict[str, Any]]
    nodes: List[Dict[str, Any]]
    query: str
    total_count: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "facts": self.facts,
            "edges": self.edges,
            "nodes": self.nodes,
            "query": self.query,
            "total_count": self.total_count
        }
    
    def to_text(self) -> str:
        """Converti in formato testuale, per la comprensione da parte dell'LLM"""
        text_parts = [f"Query di ricerca: {self.query}", f"Trovati {self.total_count} elementi correlati"]
        
        if self.facts:
            text_parts.append("\n### Fatti correlati:")
            for i, fact in enumerate(self.facts, 1):
                text_parts.append(f"{i}. {fact}")
        
        return "\n".join(text_parts)


@dataclass
class NodeInfo:
    """Informazioni sul nodo"""
    uuid: str
    name: str
    labels: List[str]
    summary: str
    attributes: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "uuid": self.uuid,
            "name": self.name,
            "labels": self.labels,
            "summary": self.summary,
            "attributes": self.attributes
        }
    
    def to_text(self) -> str:
        """Converti in formato testuale"""
        entity_type = next((l for l in self.labels if l not in ["Entity", "Node"]), "Tipo sconosciuto")
        return f"Entità: {self.name} (tipo: {entity_type})\nRiepilogo: {self.summary}"


@dataclass
class EdgeInfo:
    """Informazioni sull'arco"""
    uuid: str
    name: str
    fact: str
    source_node_uuid: str
    target_node_uuid: str
    source_node_name: Optional[str] = None
    target_node_name: Optional[str] = None
    # 时间信息
    created_at: Optional[str] = None
    valid_at: Optional[str] = None
    invalid_at: Optional[str] = None
    expired_at: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "uuid": self.uuid,
            "name": self.name,
            "fact": self.fact,
            "source_node_uuid": self.source_node_uuid,
            "target_node_uuid": self.target_node_uuid,
            "source_node_name": self.source_node_name,
            "target_node_name": self.target_node_name,
            "created_at": self.created_at,
            "valid_at": self.valid_at,
            "invalid_at": self.invalid_at,
            "expired_at": self.expired_at
        }
    
    def to_text(self, include_temporal: bool = False) -> str:
        """Converti in formato testuale"""
        source = self.source_node_name or self.source_node_uuid[:8]
        target = self.target_node_name or self.target_node_uuid[:8]
        base_text = f"Relazioni: {source} --[{self.name}]--> {target}\nFatti: {self.fact}"
        
        if include_temporal:
            valid_at = self.valid_at or "Sconosciuto"
            invalid_at = self.invalid_at or "Fino ad ora"
            base_text += f"\nValidità temporale: {valid_at} - {invalid_at}"
            if self.expired_at:
                base_text += f" (scaduto: {self.expired_at})"
        
        return base_text
    
    @property
    def is_expired(self) -> bool:
        """Se è scaduto"""
        return self.expired_at is not None
    
    @property
    def is_invalid(self) -> bool:
        """Se è non più valido"""
        return self.invalid_at is not None


@dataclass
class InsightForgeResult:
    """
    Risultati della ricerca approfondita (InsightForge)
    Contiene i risultati di ricerca di più sotto-domande e un'analisi completa
    """
    query: str
    simulation_requirement: str
    sub_queries: List[str]
    
    # 各维度检索结果
    semantic_facts: List[str] = field(default_factory=list)  # 语义搜索结果
    entity_insights: List[Dict[str, Any]] = field(default_factory=list)  # 实体洞察
    relationship_chains: List[str] = field(default_factory=list)  # 关系链
    
    # 统计信息
    total_facts: int = 0
    total_entities: int = 0
    total_relationships: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "simulation_requirement": self.simulation_requirement,
            "sub_queries": self.sub_queries,
            "semantic_facts": self.semantic_facts,
            "entity_insights": self.entity_insights,
            "relationship_chains": self.relationship_chains,
            "total_facts": self.total_facts,
            "total_entities": self.total_entities,
            "total_relationships": self.total_relationships
        }
    
    def to_text(self) -> str:
        """Converti in formato testuale dettagliato, per la comprensione da parte dell'LLM"""
        text_parts = [
            f"## Analisi approfondita delle previsioni future",
            f"Analisi del problema: {self.query}",
            f"Scenario previsto: {self.simulation_requirement}",
            f"\n### Statistiche dei dati di previsione",
            f"- Fatti di previsione correlati: {self.total_facts}elementi",
            f"- Entità coinvolte: {self.total_entities}unità",
            f"- Catena di relazioni: {self.total_relationships}elementi"
        ]
        
        # 子问题
        if self.sub_queries:
            text_parts.append(f"\n### Sottoproblemi analizzati")
            for i, sq in enumerate(self.sub_queries, 1):
                text_parts.append(f"{i}. {sq}")
        
        # 语义搜索结果
        if self.semantic_facts:
            text_parts.append(f"\n### 【Fatti chiave】(citare questi testi originali nel rapporto)")
            for i, fact in enumerate(self.semantic_facts, 1):
                text_parts.append(f"{i}. \"{fact}\"")
        
        # 实体洞察
        if self.entity_insights:
            text_parts.append(f"\n### 【Entità principali】")
            for entity in self.entity_insights:
                text_parts.append(f"- **{entity.get('name', 'Sconosciuto')}** ({entity.get('type', 'Entità')})")
                if entity.get('summary'):
                    text_parts.append(f"  Riassunto: \"{entity.get('summary')}\"")
                if entity.get('related_facts'):
                    text_parts.append(f"  Fatti correlati: {len(entity.get('related_facts', []))}elementi")
        
        # 关系链
        if self.relationship_chains:
            text_parts.append(f"\n### 【Catena di relazioni】")
            for chain in self.relationship_chains:
                text_parts.append(f"- {chain}")
        
        return "\n".join(text_parts)


@dataclass
class PanoramaResult:
    """
    Risultati della ricerca ampia (Panorama)
    Contiene tutte le informazioni correlate, inclusi i contenuti scaduti
    """
    query: str
    
    # 全部节点
    all_nodes: List[NodeInfo] = field(default_factory=list)
    # 全部边（包括过期的）
    all_edges: List[EdgeInfo] = field(default_factory=list)
    # 当前有效的事实
    active_facts: List[str] = field(default_factory=list)
    # 已过期/失效的事实（历史记录）
    historical_facts: List[str] = field(default_factory=list)
    
    # 统计
    total_nodes: int = 0
    total_edges: int = 0
    active_count: int = 0
    historical_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "all_nodes": [n.to_dict() for n in self.all_nodes],
            "all_edges": [e.to_dict() for e in self.all_edges],
            "active_facts": self.active_facts,
            "historical_facts": self.historical_facts,
            "total_nodes": self.total_nodes,
            "total_edges": self.total_edges,
            "active_count": self.active_count,
            "historical_count": self.historical_count
        }
    
    def to_text(self) -> str:
        """Converti in formato testuale (versione completa, senza troncamento)"""
        text_parts = [
            f"## Risultati della ricerca ampia (visione panoramica futura)",
            f"Query: {self.query}",
            f"\n### Informazioni statistiche",
            f"- Numero totale di nodi: {self.total_nodes}",
            f"- Numero totale di archi: {self.total_edges}",
            f"- Fatti attualmente validi: {self.active_count}elementi",
            f"- Fatti storici/scaduti: {self.historical_count}elementi"
        ]
        
        # 当前有效的事实（完整输出，不截断）
        if self.active_facts:
            text_parts.append(f"\n### 【Fatti attualmente validi】(testo originale dei risultati simulati)")
            for i, fact in enumerate(self.active_facts, 1):
                text_parts.append(f"{i}. \"{fact}\"")
        
        # 历史/过期事实（完整输出，不截断）
        if self.historical_facts:
            text_parts.append(f"\n### 【Fatti storici/scaduti】(registrazione del processo di evoluzione)")
            for i, fact in enumerate(self.historical_facts, 1):
                text_parts.append(f"{i}. \"{fact}\"")
        
        # 关键实体（完整输出，不截断）
        if self.all_nodes:
            text_parts.append(f"\n### 【Entità coinvolte】")
            for node in self.all_nodes:
                entity_type = next((l for l in node.labels if l not in ["Entity", "Node"]), "Entità")
                text_parts.append(f"- **{node.name}** ({entity_type})")
        
        return "\n".join(text_parts)


@dataclass
class AgentInterview:
    """Risultato dell'intervista di un singolo Agent"""
    agent_name: str
    agent_role: str  # 角色类型（如：学生、教师、媒体等）
    agent_bio: str  # 简介
    question: str  # 采访问题
    response: str  # 采访回答
    key_quotes: List[str] = field(default_factory=list)  # 关键引言
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_name": self.agent_name,
            "agent_role": self.agent_role,
            "agent_bio": self.agent_bio,
            "question": self.question,
            "response": self.response,
            "key_quotes": self.key_quotes
        }
    
    def to_text(self) -> str:
        text = f"**{self.agent_name}** ({self.agent_role})\n"
        # 显示完整的agent_bio，不截断
        text += f"_Introduzione: {self.agent_bio}_\n\n"
        text += f"**Q:** {self.question}\n\n"
        text += f"**A:** {self.response}\n"
        if self.key_quotes:
            text += "\n**Citazioni chiave:**\n"
            for quote in self.key_quotes:
                # 清理各种引号
                clean_quote = quote.replace('\u201c', '').replace('\u201d', '').replace('"', '')
                clean_quote = clean_quote.replace('\u300c', '').replace('\u300d', '')
                clean_quote = clean_quote.strip()
                # 去掉开头的标点
                while clean_quote and clean_quote[0] in '，,；;：:、。！？\n\r\t ':
                    clean_quote = clean_quote[1:]
                # 过滤包含问题编号的垃圾内容（问题1-9）
                skip = False
                for d in '123456789':
                    if f'\u95ee\u9898{d}' in clean_quote:
                        skip = True
                        break
                if skip:
                    continue
                # 截断过长内容（按句号截断，而非硬截断）
                if len(clean_quote) > 150:
                    dot_pos = clean_quote.find('\u3002', 80)
                    if dot_pos > 0:
                        clean_quote = clean_quote[:dot_pos + 1]
                    else:
                        clean_quote = clean_quote[:147] + "..."
                if clean_quote and len(clean_quote) >= 10:
                    text += f'> "{clean_quote}"\n'
        return text


@dataclass
class InterviewResult:
    """
    Risultati dell'intervista (Interview)
    Contiene le risposte delle interviste di più Agent simulati
    """
    interview_topic: str  # 采访主题
    interview_questions: List[str]  # 采访问题列表
    
    # 采访选择的Agent
    selected_agents: List[Dict[str, Any]] = field(default_factory=list)
    # 各Agent的采访回答
    interviews: List[AgentInterview] = field(default_factory=list)
    
    # 选择Agent的理由
    selection_reasoning: str = ""
    # 整合后的采访摘要
    summary: str = ""
    
    # 统计
    total_agents: int = 0
    interviewed_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "interview_topic": self.interview_topic,
            "interview_questions": self.interview_questions,
            "selected_agents": self.selected_agents,
            "interviews": [i.to_dict() for i in self.interviews],
            "selection_reasoning": self.selection_reasoning,
            "summary": self.summary,
            "total_agents": self.total_agents,
            "interviewed_count": self.interviewed_count
        }
    
    def to_text(self) -> str:
        """Converti in un formato testuale dettagliato, per la comprensione da parte dell'LLM e la citazione nei report"""
        text_parts = [
            "## Report di intervista approfondita",
            f"**Tema dell\'intervista:** {self.interview_topic}",
            f"**Numero di intervistati:** {self.interviewed_count} / {self.total_agents} Agent simulati",
            "\n### Motivazione della selezione degli intervistati",
            self.selection_reasoning or "(selezione automatica)",
            "\n---",
            "\n### Trascrizione dell'intervista",
        ]

        if self.interviews:
            for i, interview in enumerate(self.interviews, 1):
                text_parts.append(f"\n#### Intervista #{i}: {interview.agent_name}")
                text_parts.append(interview.to_text())
                text_parts.append("\n---")
        else:
            text_parts.append("(nessun record di intervista)\n\n---")

        text_parts.append("\n### Sintesi dell'intervista e punti chiave")
        text_parts.append(self.summary or "(nessuna sintesi)")

        return "\n".join(text_parts)


class ZepToolsService:
    """
    Servizio di strumenti di retrieval Zep
    
    【Strumenti di retrieval principali - ottimizzati】
    1. insight_forge - Retrieval di insight approfonditi (il più potente, genera automaticamente sotto-domande, retrieval multidimensionale)
    2. panorama_search - Ricerca ampia (ottenere il quadro completo, inclusi contenuti scaduti)
    3. quick_search - Ricerca semplice (retrieval rapido)
    4. interview_agents - Intervista approfondita (simula Agent intervistatori, ottieni prospettive multiple)
    
    【Strumenti di base】
    - search_graph - Ricerca semantica sul grafo
    - get_all_nodes - Ottieni tutti i nodi del grafo
    - get_all_edges - Ottieni tutti gli archi del grafo (incluse informazioni temporali)
    - get_node_detail - Ottieni i dettagli di un nodo
    - get_node_edges - Ottieni gli archi relativi a un nodo
    - get_entities_by_type - Ottieni entità per tipo
    - get_entity_summary - Ottieni il riepilogo delle relazioni di un'entità
    """
    
    # 重试配置
    MAX_RETRIES = 3
    RETRY_DELAY = 2.0
    
    def __init__(self, api_key: Optional[str] = None, llm_client: Optional[LLMClient] = None):
        self.api_key = api_key or Config.ZEP_API_KEY
        if not self.api_key:
            raise ValueError("ZEP_API_KEY non configurata")
        
        self.client = Zep(api_key=self.api_key)
        # LLM客户端用于InsightForge生成子问题
        self._llm_client = llm_client
        logger.info("Inizializzazione di ZepToolsService completata")
    
    @property
    def llm(self) -> LLMClient:
        """Inizializzazione lazy del client LLM"""
        if self._llm_client is None:
            self._llm_client = LLMClient()
        return self._llm_client
    
    def _call_with_retry(self, func, operation_name: str, max_retries: int = None):
        """Chiamata API con meccanismo di retry"""
        max_retries = max_retries or self.MAX_RETRIES
        last_exception = None
        delay = self.RETRY_DELAY
        
        for attempt in range(max_retries):
            try:
                return func()
            except Exception as e:
                last_exception = e
                if attempt < max_retries - 1:
                    logger.warning(
                        f"Zep {operation_name} tentativo n. {attempt + 1} tentativo fallito: {str(e)[:100]}, "
                        f"{delay:.1f}secondi prima di riprovare..."
                    )
                    time.sleep(delay)
                    delay *= 2
                else:
                    logger.error(f"Zep {operation_name} in {max_retries}Fallito dopo {x} tentativi: {str(e)}")
        
        raise last_exception
    
    def search_graph(
        self, 
        graph_id: str, 
        query: str, 
        limit: int = 10,
        scope: str = "edges"
    ) -> SearchResult:
        """
        Ricerca semantica sul grafo
        
        Utilizza la ricerca ibrida (semantica+BM25) per cercare informazioni rilevanti nel grafo.
        Se l'API search di Zep Cloud non è disponibile, esegue il fallback alla corrispondenza locale per parole chiave.
        
        Args:
            graph_id: ID del grafo (Standalone Graph)
            query: Query di ricerca
            limit: Numero di risultati da restituire
            scope: Ambito di ricerca, "edges" o "nodes"
            
        Returns:
            SearchResult: Risultato della ricerca
        """
        logger.info(f"Ricerca nel grafo: graph_id={graph_id}, query={query[:50]}...")
        
        # 尝试使用Zep Cloud Search API
        try:
            search_results = self._call_with_retry(
                func=lambda: self.client.graph.search(
                    graph_id=graph_id,
                    query=query,
                    limit=limit,
                    scope=scope,
                    reranker="cross_encoder"
                ),
                operation_name=f"Ricerca nel grafo (graph={graph_id})"
            )
            
            facts = []
            edges = []
            nodes = []
            
            # 解析边搜索结果
            if hasattr(search_results, 'edges') and search_results.edges:
                for edge in search_results.edges:
                    if hasattr(edge, 'fact') and edge.fact:
                        facts.append(edge.fact)
                    edges.append({
                        "uuid": getattr(edge, 'uuid_', None) or getattr(edge, 'uuid', ''),
                        "name": getattr(edge, 'name', ''),
                        "fact": getattr(edge, 'fact', ''),
                        "source_node_uuid": getattr(edge, 'source_node_uuid', ''),
                        "target_node_uuid": getattr(edge, 'target_node_uuid', ''),
                    })
            
            # 解析节点搜索结果
            if hasattr(search_results, 'nodes') and search_results.nodes:
                for node in search_results.nodes:
                    nodes.append({
                        "uuid": getattr(node, 'uuid_', None) or getattr(node, 'uuid', ''),
                        "name": getattr(node, 'name', ''),
                        "labels": getattr(node, 'labels', []),
                        "summary": getattr(node, 'summary', ''),
                    })
                    # 节点摘要也算作事实
                    if hasattr(node, 'summary') and node.summary:
                        facts.append(f"[{node.name}]: {node.summary}")
            
            logger.info(f"Ricerca completata: trovati {len(facts)} fatti rilevanti")
            
            return SearchResult(
                facts=facts,
                edges=edges,
                nodes=nodes,
                query=query,
                total_count=len(facts)
            )
            
        except Exception as e:
            logger.warning(f"Zep Search API fallita, downgrade a ricerca locale: {str(e)}")
            # 降级：使用本地关键词匹配搜索
            return self._local_search(graph_id, query, limit, scope)
    
    def _local_search(
        self, 
        graph_id: str, 
        query: str, 
        limit: int = 10,
        scope: str = "edges"
    ) -> SearchResult:
        """
        Ricerca locale per corrispondenza di parole chiave (come fallback dell'API Zep Search)
        
        Ottiene tutti gli archi/nodi, quindi esegue la corrispondenza di parole chiave in locale
        
        Args:
            graph_id: ID del grafo
            query: Query di ricerca
            limit: Numero di risultati da restituire
            scope: Ambito di ricerca
            
        Returns:
            SearchResult: Risultato della ricerca
        """
        logger.info(f"Uso della ricerca locale: query={query[:30]}...")
        
        facts = []
        edges_result = []
        nodes_result = []
        
        # 提取查询关键词（简单分词）
        query_lower = query.lower()
        keywords = [w.strip() for w in query_lower.replace(',', ' ').replace('，', ' ').split() if len(w.strip()) > 1]
        
        def match_score(text: str) -> int:
            """Calcola il punteggio di corrispondenza tra il testo e la query"""
            if not text:
                return 0
            text_lower = text.lower()
            # 完全匹配查询
            if query_lower in text_lower:
                return 100
            # 关键词匹配
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 10
            return score
        
        try:
            if scope in ["edges", "both"]:
                # 获取所有边并匹配
                all_edges = self.get_all_edges(graph_id)
                scored_edges = []
                for edge in all_edges:
                    score = match_score(edge.fact) + match_score(edge.name)
                    if score > 0:
                        scored_edges.append((score, edge))
                
                # 按分数排序
                scored_edges.sort(key=lambda x: x[0], reverse=True)
                
                for score, edge in scored_edges[:limit]:
                    if edge.fact:
                        facts.append(edge.fact)
                    edges_result.append({
                        "uuid": edge.uuid,
                        "name": edge.name,
                        "fact": edge.fact,
                        "source_node_uuid": edge.source_node_uuid,
                        "target_node_uuid": edge.target_node_uuid,
                    })
            
            if scope in ["nodes", "both"]:
                # 获取所有节点并匹配
                all_nodes = self.get_all_nodes(graph_id)
                scored_nodes = []
                for node in all_nodes:
                    score = match_score(node.name) + match_score(node.summary)
                    if score > 0:
                        scored_nodes.append((score, node))
                
                scored_nodes.sort(key=lambda x: x[0], reverse=True)
                
                for score, node in scored_nodes[:limit]:
                    nodes_result.append({
                        "uuid": node.uuid,
                        "name": node.name,
                        "labels": node.labels,
                        "summary": node.summary,
                    })
                    if node.summary:
                        facts.append(f"[{node.name}]: {node.summary}")
            
            logger.info(f"Ricerca locale completata: trovati {len(facts)} fatti rilevanti")
            
        except Exception as e:
            logger.error(f"Ricerca locale fallita: {str(e)}")
        
        return SearchResult(
            facts=facts,
            edges=edges_result,
            nodes=nodes_result,
            query=query,
            total_count=len(facts)
        )
    
    def get_all_nodes(self, graph_id: str) -> List[NodeInfo]:
        """
        Ottiene tutti i nodi del grafo (con paginazione)

        Args:
            graph_id: ID del grafo

        Returns:
            Lista di nodi
        """
        logger.info(f"Recupero del grafo {graph_id} di tutti i nodi...")

        nodes = fetch_all_nodes(self.client, graph_id)

        result = []
        for node in nodes:
            node_uuid = getattr(node, 'uuid_', None) or getattr(node, 'uuid', None) or ""
            result.append(NodeInfo(
                uuid=str(node_uuid) if node_uuid else "",
                name=node.name or "",
                labels=node.labels or [],
                summary=node.summary or "",
                attributes=node.attributes or {}
            ))

        logger.info(f"Ottenuti {len(result)} nodi")
        return result

    def get_all_edges(self, graph_id: str, include_temporal: bool = True) -> List[EdgeInfo]:
        """
        Ottieni tutti gli archi del grafo (acquisizione paginata, incluse le informazioni temporali)

        Args:
            graph_id: ID del grafo
            include_temporal: Se includere le informazioni temporali (predefinito True)

        Returns:
            Elenco degli archi (inclusi created_at, valid_at, invalid_at, expired_at)
        """
        logger.info(f"Recupero del grafo {graph_id} di tutti gli archi...")

        edges = fetch_all_edges(self.client, graph_id)

        result = []
        for edge in edges:
            edge_uuid = getattr(edge, 'uuid_', None) or getattr(edge, 'uuid', None) or ""
            edge_info = EdgeInfo(
                uuid=str(edge_uuid) if edge_uuid else "",
                name=edge.name or "",
                fact=edge.fact or "",
                source_node_uuid=edge.source_node_uuid or "",
                target_node_uuid=edge.target_node_uuid or ""
            )

            # 添加时间信息
            if include_temporal:
                edge_info.created_at = getattr(edge, 'created_at', None)
                edge_info.valid_at = getattr(edge, 'valid_at', None)
                edge_info.invalid_at = getattr(edge, 'invalid_at', None)
                edge_info.expired_at = getattr(edge, 'expired_at', None)

            result.append(edge_info)

        logger.info(f"Ottenuti {len(result)} archi")
        return result
    
    def get_node_detail(self, node_uuid: str) -> Optional[NodeInfo]:
        """
        Ottieni le informazioni dettagliate di un singolo nodo
        
        Args:
            node_uuid: UUID del nodo
            
        Returns:
            Informazioni del nodo o None
        """
        logger.info(f"Recupero dettagli nodo: {node_uuid[:8]}...")
        
        try:
            node = self._call_with_retry(
                func=lambda: self.client.graph.node.get(uuid_=node_uuid),
                operation_name=f"Recupero dettagli nodo (uuid={node_uuid[:8]}...)"
            )
            
            if not node:
                return None
            
            return NodeInfo(
                uuid=getattr(node, 'uuid_', None) or getattr(node, 'uuid', ''),
                name=node.name or "",
                labels=node.labels or [],
                summary=node.summary or "",
                attributes=node.attributes or {}
            )
        except Exception as e:
            logger.error(f"Recupero dettagli nodo fallito: {str(e)}")
            return None
    
    def get_node_edges(self, graph_id: str, node_uuid: str) -> List[EdgeInfo]:
        """
        Ottieni tutti gli archi relativi a un nodo
        
        Acquisendo tutti gli archi del grafo, quindi filtrando gli archi relativi al nodo specificato
        
        Args:
            graph_id: ID del grafo
            node_uuid: UUID del nodo
            
        Returns:
            Elenco degli archi
        """
        logger.info(f"Recupero archi del nodo {node_uuid[:8]}... archi correlati")
        
        try:
            # 获取图谱所有边，然后过滤
            all_edges = self.get_all_edges(graph_id)
            
            result = []
            for edge in all_edges:
                # 检查边是否与指定节点相关（作为源或目标）
                if edge.source_node_uuid == node_uuid or edge.target_node_uuid == node_uuid:
                    result.append(edge)
            
            logger.info(f"Trovati {len(result)} archi correlati al nodo")
            return result
            
        except Exception as e:
            logger.warning(f"Recupero archi del nodo fallito: {str(e)}")
            return []
    
    def get_entities_by_type(
        self, 
        graph_id: str, 
        entity_type: str
    ) -> List[NodeInfo]:
        """
        Ottieni entità per tipo
        
        Args:
            graph_id: ID del grafo
            entity_type: Tipo di entità (ad es. Student, PublicFigure ecc.)
            
        Returns:
            Elenco delle entità corrispondenti al tipo
        """
        logger.info(f"Recupero del tipo {entity_type} delle entità...")
        
        all_nodes = self.get_all_nodes(graph_id)
        
        filtered = []
        for node in all_nodes:
            # 检查labels是否包含指定类型
            if entity_type in node.labels:
                filtered.append(node)
        
        logger.info(f"Trovati {len(filtered)} elementi di tipo {entity_type} entità di tipo ")
        return filtered
    
    def get_entity_summary(
        self, 
        graph_id: str, 
        entity_name: str
    ) -> Dict[str, Any]:
        """
        Ottieni il riepilogo delle relazioni dell'entità specificata
        
        Cerca tutte le informazioni relative a tale entità e genera un riepilogo
        
        Args:
            graph_id: ID del grafo
            entity_name: Nome dell'entità
            
        Returns:
            Informazioni di riepilogo dell'entità
        """
        logger.info(f"Recupero entità {entity_name} riepilogo delle relazioni...")
        
        # 先搜索该实体相关的信息
        search_result = self.search_graph(
            graph_id=graph_id,
            query=entity_name,
            limit=20
        )
        
        # 尝试在所有节点中找到该实体
        all_nodes = self.get_all_nodes(graph_id)
        entity_node = None
        for node in all_nodes:
            if node.name.lower() == entity_name.lower():
                entity_node = node
                break
        
        related_edges = []
        if entity_node:
            # 传入graph_id参数
            related_edges = self.get_node_edges(graph_id, entity_node.uuid)
        
        return {
            "entity_name": entity_name,
            "entity_info": entity_node.to_dict() if entity_node else None,
            "related_facts": search_result.facts,
            "related_edges": [e.to_dict() for e in related_edges],
            "total_relations": len(related_edges)
        }
    
    def get_graph_statistics(self, graph_id: str) -> Dict[str, Any]:
        """
        Ottieni le informazioni statistiche del grafo
        
        Args:
            graph_id: ID del grafo
            
        Returns:
            Informazioni statistiche
        """
        logger.info(f"Recupero del grafo {graph_id} statistiche di ...")
        
        nodes = self.get_all_nodes(graph_id)
        edges = self.get_all_edges(graph_id)
        
        # 统计实体类型分布
        entity_types = {}
        for node in nodes:
            for label in node.labels:
                if label not in ["Entity", "Node"]:
                    entity_types[label] = entity_types.get(label, 0) + 1
        
        # 统计关系类型分布
        relation_types = {}
        for edge in edges:
            relation_types[edge.name] = relation_types.get(edge.name, 0) + 1
        
        return {
            "graph_id": graph_id,
            "total_nodes": len(nodes),
            "total_edges": len(edges),
            "entity_types": entity_types,
            "relation_types": relation_types
        }
    
    def get_simulation_context(
        self, 
        graph_id: str,
        simulation_requirement: str,
        limit: int = 30
    ) -> Dict[str, Any]:
        """
        Ottieni le informazioni di contesto relative alla simulazione
        
        Ricerca completa di tutte le informazioni relative ai requisiti di simulazione
        
        Args:
            graph_id: ID del grafo
            simulation_requirement: Descrizione dei requisiti di simulazione
            limit: Limite di quantità per ciascun tipo di informazione
            
        Returns:
            Informazioni di contesto della simulazione
        """
        logger.info(f"Recupero contesto di simulazione: {simulation_requirement[:50]}...")
        
        # 搜索与模拟需求相关的信息
        search_result = self.search_graph(
            graph_id=graph_id,
            query=simulation_requirement,
            limit=limit
        )
        
        # 获取图谱统计
        stats = self.get_graph_statistics(graph_id)
        
        # 获取所有实体节点
        all_nodes = self.get_all_nodes(graph_id)
        
        # 筛选有实际类型的实体（非纯Entity节点）
        entities = []
        for node in all_nodes:
            custom_labels = [l for l in node.labels if l not in ["Entity", "Node"]]
            if custom_labels:
                entities.append({
                    "name": node.name,
                    "type": custom_labels[0],
                    "summary": node.summary
                })
        
        return {
            "simulation_requirement": simulation_requirement,
            "related_facts": search_result.facts,
            "graph_statistics": stats,
            "entities": entities[:limit],  # 限制数量
            "total_entities": len(entities)
        }
    
    # ========== 核心检索工具（优化后） ==========
    
    def insight_forge(
        self,
        graph_id: str,
        query: str,
        simulation_requirement: str,
        report_context: str = "",
        max_sub_queries: int = 5
    ) -> InsightForgeResult:
        """
        【InsightForge - Ricerca approfondita di insight】
        
        La funzione di ricerca ibrida più potente, scompone automaticamente la domanda e ricerca in più dimensioni:
        1. Utilizza l'LLM per scomporre la domanda in più sotto-domande
        2. Esegue una ricerca semantica per ciascuna sotto-domanda
        3. Estrae le entità rilevanti e ne ottiene le informazioni dettagliate
        4. Traccia le catene di relazioni
        5. Integra tutti i risultati e genera insight approfonditi
        
        Args:
            graph_id: ID del grafo
            query: Domanda dell'utente
            simulation_requirement: Descrizione dei requisiti di simulazione
            report_context: Contesto del report (opzionale, per una generazione più precisa delle sotto-domande)
            max_sub_queries: Numero massimo di sotto-domande
            
        Returns:
            InsightForgeResult: Risultato della ricerca approfondita di insight
        """
        logger.info(f"InsightForge ricerca approfondita: {query[:50]}...")
        
        result = InsightForgeResult(
            query=query,
            simulation_requirement=simulation_requirement,
            sub_queries=[]
        )
        
        # Step 1: 使用LLM生成子问题
        sub_queries = self._generate_sub_queries(
            query=query,
            simulation_requirement=simulation_requirement,
            report_context=report_context,
            max_queries=max_sub_queries
        )
        result.sub_queries = sub_queries
        logger.info(f"Genera {len(sub_queries)} sotto-domande")
        
        # Step 2: 对每个子问题进行语义搜索
        all_facts = []
        all_edges = []
        seen_facts = set()
        
        for sub_query in sub_queries:
            search_result = self.search_graph(
                graph_id=graph_id,
                query=sub_query,
                limit=15,
                scope="edges"
            )
            
            for fact in search_result.facts:
                if fact not in seen_facts:
                    all_facts.append(fact)
                    seen_facts.add(fact)
            
            all_edges.extend(search_result.edges)
        
        # 对原始问题也进行搜索
        main_search = self.search_graph(
            graph_id=graph_id,
            query=query,
            limit=20,
            scope="edges"
        )
        for fact in main_search.facts:
            if fact not in seen_facts:
                all_facts.append(fact)
                seen_facts.add(fact)
        
        result.semantic_facts = all_facts
        result.total_facts = len(all_facts)
        
        # Step 3: 从边中提取相关实体UUID，只获取这些实体的信息（不获取全部节点）
        entity_uuids = set()
        for edge_data in all_edges:
            if isinstance(edge_data, dict):
                source_uuid = edge_data.get('source_node_uuid', '')
                target_uuid = edge_data.get('target_node_uuid', '')
                if source_uuid:
                    entity_uuids.add(source_uuid)
                if target_uuid:
                    entity_uuids.add(target_uuid)
        
        # 获取所有相关实体的详情（不限制数量，完整输出）
        entity_insights = []
        node_map = {}  # 用于后续关系链构建
        
        for uuid in list(entity_uuids):  # 处理所有实体，不截断
            if not uuid:
                continue
            try:
                # 单独获取每个相关节点的信息
                node = self.get_node_detail(uuid)
                if node:
                    node_map[uuid] = node
                    entity_type = next((l for l in node.labels if l not in ["Entity", "Node"]), "Entità")
                    
                    # 获取该实体相关的所有事实（不截断）
                    related_facts = [
                        f for f in all_facts 
                        if node.name.lower() in f.lower()
                    ]
                    
                    entity_insights.append({
                        "uuid": node.uuid,
                        "name": node.name,
                        "type": entity_type,
                        "summary": node.summary,
                        "related_facts": related_facts  # 完整输出，不截断
                    })
            except Exception as e:
                logger.debug(f"Recupero archi del nodo {uuid} fallita: {e}")
                continue
        
        result.entity_insights = entity_insights
        result.total_entities = len(entity_insights)
        
        # Step 4: 构建所有关系链（不限制数量）
        relationship_chains = []
        for edge_data in all_edges:  # 处理所有边，不截断
            if isinstance(edge_data, dict):
                source_uuid = edge_data.get('source_node_uuid', '')
                target_uuid = edge_data.get('target_node_uuid', '')
                relation_name = edge_data.get('name', '')
                
                source_name = node_map.get(source_uuid, NodeInfo('', '', [], '', {})).name or source_uuid[:8]
                target_name = node_map.get(target_uuid, NodeInfo('', '', [], '', {})).name or target_uuid[:8]
                
                chain = f"{source_name} --[{relation_name}]--> {target_name}"
                if chain not in relationship_chains:
                    relationship_chains.append(chain)
        
        result.relationship_chains = relationship_chains
        result.total_relationships = len(relationship_chains)
        
        logger.info(f"InsightForge completato: {result.total_facts}fatti, {result.total_entities}entità, {result.total_relationships}relazioni")
        return result
    
    def _generate_sub_queries(
        self,
        query: str,
        simulation_requirement: str,
        report_context: str = "",
        max_queries: int = 5
    ) -> List[str]:
        """
        Genera sotto-domande utilizzando l'LLM
        
        Scompone una domanda complessa in più sotto-domande che possono essere ricercate in modo indipendente
        """
        system_prompt = """Sei un esperto di analisi delle domande. Il tuo compito è scomporre una domanda complessa in più sotto-domande che possono essere osservate in modo indipendente nel mondo simulato.

Requisiti:
1. Ogni sotto-domanda deve essere sufficientemente specifica da poter trovare comportamenti o eventi rilevanti degli Agent nel mondo simulato
2. Le sotto-domande devono coprire le diverse dimensioni della domanda originale (come: chi, cosa, perché, come, quando, dove)
3. Le sotto-domande devono essere correlate allo scenario di simulazione
4. Restituisci il formato JSON: {"sub_queries": ["sotto-domanda 1", "sotto-domanda 2", ...]}"""

        user_prompt = f"""Contesto del requisito di simulazione:
{simulation_requirement}

{f"Contesto del report:{report_context[:500]}" if report_context else ""}

Si prega di scomporre la seguente domanda in{max_queries}sotto-domande:
{query}

Restituisci un elenco di sotto-domande in formato JSON."""

        try:
            response = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3
            )
            
            sub_queries = response.get("sub_queries", [])
            # 确保是字符串列表
            return [str(sq) for sq in sub_queries[:max_queries]]
            
        except Exception as e:
            logger.warning(f"Generazione delle sotto-domande fallita: {str(e)}, utilizzo delle sotto-domande predefinite")
            # 降级：返回基于原问题的变体
            return [
                query,
                f"{query} principali partecipanti di",
                f"{query} cause e impatti di",
                f"{query} processo di sviluppo di"
            ][:max_queries]
    
    def panorama_search(
        self,
        graph_id: str,
        query: str,
        include_expired: bool = True,
        limit: int = 50
    ) -> PanoramaResult:
        """
        【PanoramaSearch - Ricerca ampia】
        
        Ottieni una vista completa, inclusi tutti i contenuti rilevanti e le informazioni storiche/scadute:
        1. Ottieni tutti i nodi rilevanti
        2. Ottieni tutti gli archi (inclusi quelli scaduti/invalidi)
        3. Classifica e organizza le informazioni correnti valide e quelle storiche
        
        Questo strumento è adatto a scenari in cui è necessario comprendere il quadro completo degli eventi e tracciarne l'evoluzione.
        
        Args:
            graph_id: ID del grafo
            query: Query di ricerca (per l'ordinamento per rilevanza)
            include_expired: Se includere contenuti scaduti (predefinito True)
            limit: Limite del numero di risultati restituiti
            
        Returns:
            PanoramaResult: Risultato della ricerca ampia
        """
        logger.info(f"Ricerca ampia PanoramaSearch: {query[:50]}...")
        
        result = PanoramaResult(query=query)
        
        # 获取所有节点
        all_nodes = self.get_all_nodes(graph_id)
        node_map = {n.uuid: n for n in all_nodes}
        result.all_nodes = all_nodes
        result.total_nodes = len(all_nodes)
        
        # 获取所有边（包含时间信息）
        all_edges = self.get_all_edges(graph_id, include_temporal=True)
        result.all_edges = all_edges
        result.total_edges = len(all_edges)
        
        # 分类事实
        active_facts = []
        historical_facts = []
        
        for edge in all_edges:
            if not edge.fact:
                continue
            
            # 为事实添加实体名称
            source_name = node_map.get(edge.source_node_uuid, NodeInfo('', '', [], '', {})).name or edge.source_node_uuid[:8]
            target_name = node_map.get(edge.target_node_uuid, NodeInfo('', '', [], '', {})).name or edge.target_node_uuid[:8]
            
            # 判断是否过期/失效
            is_historical = edge.is_expired or edge.is_invalid
            
            if is_historical:
                # 历史/过期事实，添加时间标记
                valid_at = edge.valid_at or "Sconosciuto"
                invalid_at = edge.invalid_at or edge.expired_at or "Sconosciuto"
                fact_with_time = f"[{valid_at} - {invalid_at}] {edge.fact}"
                historical_facts.append(fact_with_time)
            else:
                # 当前有效事实
                active_facts.append(edge.fact)
        
        # 基于查询进行相关性排序
        query_lower = query.lower()
        keywords = [w.strip() for w in query_lower.replace(',', ' ').replace('，', ' ').split() if len(w.strip()) > 1]
        
        def relevance_score(fact: str) -> int:
            fact_lower = fact.lower()
            score = 0
            if query_lower in fact_lower:
                score += 100
            for kw in keywords:
                if kw in fact_lower:
                    score += 10
            return score
        
        # 排序并限制数量
        active_facts.sort(key=relevance_score, reverse=True)
        historical_facts.sort(key=relevance_score, reverse=True)
        
        result.active_facts = active_facts[:limit]
        result.historical_facts = historical_facts[:limit] if include_expired else []
        result.active_count = len(active_facts)
        result.historical_count = len(historical_facts)
        
        logger.info(f"PanoramaSearch completato: {result.active_count}validi, {result.historical_count}voci di cronologia")
        return result
    
    def quick_search(
        self,
        graph_id: str,
        query: str,
        limit: int = 10
    ) -> SearchResult:
        """
        【QuickSearch - Ricerca semplice】
        
        Strumento di ricerca rapido e leggero:
        1. Chiama direttamente la ricerca semantica di Zep
        2. Restituisce i risultati più rilevanti
        3. Adatto a esigenze di ricerca semplici e dirette
        
        Args:
            graph_id: ID del grafo
            query: Query di ricerca
            limit: Numero di risultati restituiti
            
        Returns:
            SearchResult: Risultato della ricerca
        """
        logger.info(f"QuickSearch ricerca semplice: {query[:50]}...")
        
        # 直接调用现有的search_graph方法
        result = self.search_graph(
            graph_id=graph_id,
            query=query,
            limit=limit,
            scope="edges"
        )
        
        logger.info(f"QuickSearch completata: {result.total_count}risultati")
        return result
    
    def interview_agents(
        self,
        simulation_id: str,
        interview_requirement: str,
        simulation_requirement: str = "",
        max_agents: int = 5,
        custom_questions: List[str] = None
    ) -> InterviewResult:
        """
        【InterviewAgents - Intervista approfondita】
        
        Chiama la vera API di intervista OASIS, intervista gli Agent in esecuzione nella simulazione:
        1. Legge automaticamente i file dei profili per conoscere tutti gli Agent simulati
        2. Utilizza l'LLM per analizzare i requisiti dell'intervista e selezionare intelligentemente gli Agent più rilevanti
        3. Utilizza l'LLM per generare le domande dell'intervista
        4. Chiama l'interfaccia /api/simulation/interview/batch per condurre la vera intervista (intervista simultanea su due piattaforme)
        5. Integra tutti i risultati delle interviste e genera il report dell'intervista
        
        【Importante】Questa funzione richiede che l'ambiente di simulazione sia in esecuzione (ambiente OASIS non chiuso)
        
        【Scenari d'uso】
        - Necessità di comprendere le opinioni sugli eventi dal punto di vista di diversi ruoli
        - Necessità di raccogliere opinioni e punti di vista da più parti
        - Necessità di ottenere le risposte reali degli Agent simulati (non simulate dall'LLM)
        
        Args:
            simulation_id: ID della simulazione (per individuare i file dei profili e chiamare l'API di intervista)
            interview_requirement: Descrizione dei requisiti dell'intervista (non strutturata, ad es. "comprendere le opinioni degli studenti sugli eventi")
            simulation_requirement: Contesto dei requisiti di simulazione (opzionale)
            max_agents: Numero massimo di Agent da intervistare
            custom_questions: Domande di intervista personalizzate (opzionale, se non fornite vengono generate automaticamente)
            
        Returns:
            InterviewResult: Risultato dell'intervista
        """
        from .simulation_runner import SimulationRunner
        
        logger.info(f"InterviewAgents intervista approfondita (API reale): {interview_requirement[:50]}...")
        
        result = InterviewResult(
            interview_topic=interview_requirement,
            interview_questions=custom_questions or []
        )
        
        # Step 1: 读取人设文件
        profiles = self._load_agent_profiles(simulation_id)
        
        if not profiles:
            logger.warning(f"Nessun file di persona simulata trovato per {simulation_id} file di impostazione del personaggio")
            result.summary = "Nessun file di profilo di Agent disponibile per l'intervista trovato"
            return result
        
        result.total_agents = len(profiles)
        logger.info(f"Caricati {len(profiles)} profili Agent")
        
        # Step 2: 使用LLM选择要采访的Agent（返回agent_id列表）
        selected_agents, selected_indices, selection_reasoning = self._select_agents_for_interview(
            profiles=profiles,
            interview_requirement=interview_requirement,
            simulation_requirement=simulation_requirement,
            max_agents=max_agents
        )
        
        result.selected_agents = selected_agents
        result.selection_reasoning = selection_reasoning
        logger.info(f"Selezionati {len(selected_agents)} Agent per l\'intervista: {selected_indices}")
        
        # Step 3: 生成采访问题（如果没有提供）
        if not result.interview_questions:
            result.interview_questions = self._generate_interview_questions(
                interview_requirement=interview_requirement,
                simulation_requirement=simulation_requirement,
                selected_agents=selected_agents
            )
            logger.info(f"Generati {len(result.interview_questions)} domande di intervista")
        
        # 将问题合并为一个采访prompt
        combined_prompt = "\n".join([f"{i+1}. {q}" for i, q in enumerate(result.interview_questions)])
        
        # 添加优化前缀，约束Agent回复格式
        INTERVIEW_PROMPT_PREFIX = (
            "Stai sostenendo un'intervista. Combina il tuo profilo, tutti i ricordi e le azioni passate,"
            "Rispondi direttamente alla seguente domanda in formato testo semplice.\n"
            "Requisiti di risposta:\n"
            "1. Rispondi direttamente in linguaggio naturale, non chiamare alcuno strumento\n"
            "2. Non restituire il formato JSON o il formato di chiamata degli strumenti\n"
            "3. Non utilizzare titoli Markdown (come #, ##, ###)\n"
            "4. Rispondi una per una secondo il numero della domanda, ogni risposta inizia con «Domanda X:» (X è il numero della domanda)\n"
            "5. Separa le risposte di ogni domanda con una riga vuota\n"
            "6. Le risposte devono avere contenuto sostanziale, ogni domanda deve avere almeno 2-3 frasi di risposta\n\n"
        )
        optimized_prompt = f"{INTERVIEW_PROMPT_PREFIX}{combined_prompt}"
        
        # Step 4: 调用真实的采访API（不指定platform，默认双平台同时采访）
        try:
            # 构建批量采访列表（不指定platform，双平台采访）
            interviews_request = []
            for agent_idx in selected_indices:
                interviews_request.append({
                    "agent_id": agent_idx,
                    "prompt": optimized_prompt  # 使用优化后的prompt
                    # 不指定platform，API会在twitter和reddit两个平台都采访
                })
            
            logger.info(f"Chiamata API intervista batch (doppia piattaforma): {len(interviews_request)} Agent")
            
            # 调用 SimulationRunner 的批量采访方法（不传platform，双平台采访）
            api_result = SimulationRunner.interview_agents_batch(
                simulation_id=simulation_id,
                interviews=interviews_request,
                platform=None,  # 不指定platform，双平台采访
                timeout=180.0   # 双平台需要更长超时
            )
            
            logger.info(f"L\'API intervista ha restituito: {api_result.get('interviews_count', 0)} risultati, success={api_result.get('success')}")
            
            # 检查API调用是否成功
            if not api_result.get("success", False):
                error_msg = api_result.get("error", "Errore sconosciuto")
                logger.warning(f"L\'API intervista ha restituito un errore: {error_msg}")
                result.summary = f"Chiamata API intervista fallita: {error_msg}Verificare lo stato dell\'ambiente di simulazione OASIS."
                return result
            
            # Step 5: 解析API返回结果，构建AgentInterview对象
            # 双平台模式返回格式: {"twitter_0": {...}, "reddit_0": {...}, "twitter_1": {...}, ...}
            api_data = api_result.get("result", {})
            results_dict = api_data.get("results", {}) if isinstance(api_data, dict) else {}
            
            for i, agent_idx in enumerate(selected_indices):
                agent = selected_agents[i]
                agent_name = agent.get("realname", agent.get("username", f"Agent_{agent_idx}"))
                agent_role = agent.get("profession", "Sconosciuto")
                agent_bio = agent.get("bio", "")
                
                # 获取该Agent在两个平台的采访结果
                twitter_result = results_dict.get(f"twitter_{agent_idx}", {})
                reddit_result = results_dict.get(f"reddit_{agent_idx}", {})
                
                twitter_response = twitter_result.get("response", "")
                reddit_response = reddit_result.get("response", "")

                # 清理可能的工具调用 JSON 包裹
                twitter_response = self._clean_tool_call_response(twitter_response)
                reddit_response = self._clean_tool_call_response(reddit_response)

                # 始终输出双平台标记
                twitter_text = twitter_response if twitter_response else "(Nessuna risposta ricevuta da questa piattaforma)"
                reddit_text = reddit_response if reddit_response else "(Nessuna risposta ricevuta da questa piattaforma)"
                response_text = f"[Risposta piattaforma Twitter]\n{twitter_text}\n\n【Risposta della piattaforma Reddit】\n{reddit_text}"

                # 提取关键引言（从两个平台的回答中）
                import re
                combined_responses = f"{twitter_response} {reddit_response}"

                # 清理响应文本：去掉标记、编号、Markdown 等干扰
                clean_text = re.sub(r'#{1,6}\s+', '', combined_responses)
                clean_text = re.sub(r'\{[^}]*tool_name[^}]*\}', '', clean_text)
                clean_text = re.sub(r'[*_`|>~\-]{2,}', '', clean_text)
                clean_text = re.sub(r'Domanda\d+[：:]\s*', '', clean_text)
                clean_text = re.sub(r'【[^】]+】', '', clean_text)

                # 策略1（主）: 提取完整的有实质内容的句子
                sentences = re.split(r'[。！？]', clean_text)
                meaningful = [
                    s.strip() for s in sentences
                    if 20 <= len(s.strip()) <= 150
                    and not re.match(r'^[\s\W，,；;：:、]+', s.strip())
                    and not s.strip().startswith(('{', 'Domanda'))
                ]
                meaningful.sort(key=len, reverse=True)
                key_quotes = [s + "。" for s in meaningful[:3]]

                # 策略2（补充）: 正确配对的中文引号「」内长文本
                if not key_quotes:
                    paired = re.findall(r'\u201c([^\u201c\u201d]{15,100})\u201d', clean_text)
                    paired += re.findall(r'\u300c([^\u300c\u300d]{15,100})\u300d', clean_text)
                    key_quotes = [q for q in paired if not re.match(r'^[，,；;：:、]', q)][:3]
                
                interview = AgentInterview(
                    agent_name=agent_name,
                    agent_role=agent_role,
                    agent_bio=agent_bio[:1000],  # 扩大bio长度限制
                    question=combined_prompt,
                    response=response_text,
                    key_quotes=key_quotes[:5]
                )
                result.interviews.append(interview)
            
            result.interviewed_count = len(result.interviews)
            
        except ValueError as e:
            # 模拟环境未运行
            logger.warning(f"Chiamata API dell\'intervista non riuscita (ambiente non in esecuzione?): {e}")
            result.summary = f"Intervista non riuscita: {str(e)}. L\'ambiente di simulazione potrebbe essere chiuso, assicurati che l\'ambiente OASIS sia in esecuzione."
            return result
        except Exception as e:
            logger.error(f"Chiamata API dell\'intervista anomala: {e}")
            import traceback
            logger.error(traceback.format_exc())
            result.summary = f"Si è verificato un errore durante l\'intervista: {str(e)}"
            return result
        
        # Step 6: 生成采访摘要
        if result.interviews:
            result.summary = self._generate_interview_summary(
                interviews=result.interviews,
                interview_requirement=interview_requirement
            )
        
        logger.info(f"InterviewAgents completato: intervistati {result.interviewed_count} Agent (doppia piattaforma)")
        return result
    
    @staticmethod
    def _clean_tool_call_response(response: str) -> str:
        """Rimuove il wrapper delle chiamate agli strumenti JSON nelle risposte dell'Agent, estraendo il contenuto effettivo"""
        if not response or not response.strip().startswith('{'):
            return response
        text = response.strip()
        if 'tool_name' not in text[:80]:
            return response
        import re as _re
        try:
            data = json.loads(text)
            if isinstance(data, dict) and 'arguments' in data:
                for key in ('content', 'text', 'body', 'message', 'reply'):
                    if key in data['arguments']:
                        return str(data['arguments'][key])
        except (json.JSONDecodeError, KeyError, TypeError):
            match = _re.search(r'"content"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
            if match:
                return match.group(1).replace('\\n', '\n').replace('\\"', '"')
        return response

    def _load_agent_profiles(self, simulation_id: str) -> List[Dict[str, Any]]:
        """Carica il file del profilo dell'Agent simulato"""
        import os
        import csv
        
        # 构建人设文件路径
        sim_dir = os.path.join(
            os.path.dirname(__file__), 
            f'../../uploads/simulations/{simulation_id}'
        )
        
        profiles = []
        
        # 优先尝试读取Reddit JSON格式
        reddit_profile_path = os.path.join(sim_dir, "reddit_profiles.json")
        if os.path.exists(reddit_profile_path):
            try:
                with open(reddit_profile_path, 'r', encoding='utf-8') as f:
                    profiles = json.load(f)
                logger.info(f"Caricati da reddit_profiles.json {len(profiles)} profili")
                return profiles
            except Exception as e:
                logger.warning(f"Lettura di reddit_profiles.json non riuscita: {e}")
        
        # 尝试读取Twitter CSV格式
        twitter_profile_path = os.path.join(sim_dir, "twitter_profiles.csv")
        if os.path.exists(twitter_profile_path):
            try:
                with open(twitter_profile_path, 'r', encoding='utf-8') as f:
                    reader = csv.DictReader(f)
                    for row in reader:
                        # CSV格式转换为统一格式
                        profiles.append({
                            "realname": row.get("name", ""),
                            "username": row.get("username", ""),
                            "bio": row.get("description", ""),
                            "persona": row.get("user_char", ""),
                            "profession": "Sconosciuto"
                        })
                logger.info(f"Caricati da twitter_profiles.csv {len(profiles)} profili")
                return profiles
            except Exception as e:
                logger.warning(f"Lettura di twitter_profiles.csv non riuscita: {e}")
        
        return profiles
    
    def _select_agents_for_interview(
        self,
        profiles: List[Dict[str, Any]],
        interview_requirement: str,
        simulation_requirement: str,
        max_agents: int
    ) -> tuple:
        """
        Usa l'LLM per selezionare gli Agent da intervistare
        
        Returns:
            tuple: (selected_agents, selected_indices, reasoning)
                - selected_agents: lista completa delle informazioni sugli Agent selezionati
                - selected_indices: lista degli indici degli Agent selezionati (per le chiamate API)
                - reasoning: motivazione della selezione
        """
        
        # 构建Agent摘要列表
        agent_summaries = []
        for i, profile in enumerate(profiles):
            summary = {
                "index": i,
                "name": profile.get("realname", profile.get("username", f"Agent_{i}")),
                "profession": profile.get("profession", "Sconosciuto"),
                "bio": profile.get("bio", "")[:200],
                "interested_topics": profile.get("interested_topics", [])
            }
            agent_summaries.append(summary)
        
        system_prompt = """Sei un esperto professionista di pianificazione di interviste. Il tuo compito è selezionare, dalla lista degli Agent simulati, i soggetti più adatti all'intervista in base alle esigenze dell'intervista.

Criteri di selezione:
1. L'identità/professione dell'Agent è pertinente al tema dell'intervista
2. L'Agent potrebbe avere punti di vista unici o di valore
3. Selezionare prospettive diversificate (ad es.: sostenitori, oppositori, neutrali, professionisti, ecc.)
4. Dare priorità ai ruoli direttamente coinvolti nell'evento

Restituisci il formato JSON:
{
    "selected_indices": [lista degli indici degli Agent selezionati],
    "reasoning": "spiegazione della motivazione della selezione"
}"""

        user_prompt = f"""Requisiti dell\'intervista:
{interview_requirement}

Contesto della simulazione:
{simulation_requirement if simulation_requirement else "Non fornito"}

Elenco degli Agent selezionabili (totale{len(agent_summaries)}):
{json.dumps(agent_summaries, ensure_ascii=False, indent=2)}

Seleziona al massimo{max_agents} Agent più adatti all\'intervista e spiega i motivi della scelta."""

        try:
            response = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3
            )
            
            selected_indices = response.get("selected_indices", [])[:max_agents]
            reasoning = response.get("reasoning", "Selezione automatica basata sulla pertinenza")
            
            # 获取选中的Agent完整信息
            selected_agents = []
            valid_indices = []
            for idx in selected_indices:
                if 0 <= idx < len(profiles):
                    selected_agents.append(profiles[idx])
                    valid_indices.append(idx)
            
            return selected_agents, valid_indices, reasoning
            
        except Exception as e:
            logger.warning(f"Selezione degli Agent da parte dell\'LLM non riuscita, utilizzo della selezione predefinita: {e}")
            # 降级：选择前N个
            selected = profiles[:max_agents]
            indices = list(range(min(max_agents, len(profiles))))
            return selected, indices, "Usa la strategia di selezione predefinita"
    
    def _generate_interview_questions(
        self,
        interview_requirement: str,
        simulation_requirement: str,
        selected_agents: List[Dict[str, Any]]
    ) -> List[str]:
        """Usa l'LLM per generare le domande dell'intervista"""
        
        agent_roles = [a.get("profession", "Sconosciuto") for a in selected_agents]
        
        system_prompt = """Sei un giornalista/intervistatore professionista. In base alle esigenze dell'intervista, genera da 3 a 5 domande di intervista approfondite.

Requisiti delle domande:
1. Domande aperte, che incoraggiano risposte dettagliate
2. Rivolte a ruoli diversi potrebbero avere risposte diverse
3. Coprire più dimensioni: fatti, opinioni, sensazioni, ecc.
4. Linguaggio naturale, come in una vera intervista
5. Ogni domanda entro 50 caratteri, concisa e chiara
6. Domande dirette, senza includere spiegazioni di contesto o prefissi

Restituisci il formato JSON: {"questions": ["Domanda 1", "Domanda 2", ...]}"""

        user_prompt = f"""Requisiti dell\'intervista: {interview_requirement}

Contesto della simulazione: {simulation_requirement if simulation_requirement else "Non fornito"}

Ruolo dell\'intervistato: {', '.join(agent_roles)}

Genera da 3 a 5 domande per l\'intervista."""

        try:
            response = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.5
            )
            
            return response.get("questions", [f"Informazioni su{interview_requirement}, qual è la sua opinione?"])
            
        except Exception as e:
            logger.warning(f"Generazione delle domande dell\'intervista non riuscita: {e}")
            return [
                f"Informazioni su{interview_requirement}, qual è il suo punto di vista?",
                "Quale impatto ha questo evento su di lei o sul gruppo che rappresenta?",
                "Secondo lei come si dovrebbe risolvere o migliorare questo problema?"
            ]
    
    def _generate_interview_summary(
        self,
        interviews: List[AgentInterview],
        interview_requirement: str
    ) -> str:
        """Genera il riassunto dell'intervista"""
        
        if not interviews:
            return "Nessuna intervista completata"
        
        # 收集所有采访内容
        interview_texts = []
        for interview in interviews:
            interview_texts.append(f"【{interview.agent_name}（{interview.agent_role}）】\n{interview.response[:500]}")
        
        system_prompt = """Sei un redattore giornalistico professionista. Sulla base delle risposte di più intervistati, genera un riassunto dell'intervista.

Requisiti del riassunto:
1. Estrai i principali punti di vista delle varie parti
2. Indica i punti di consenso e di divergenza tra le opinioni
3. Evidenzia le citazioni di valore
4. Obiettivo e neutrale, senza favorire alcuna parte
5. Entro 1000 caratteri

Vincoli di formato (obbligatori):
- Usa paragrafi di testo semplice, separando le diverse parti con righe vuote
- Non usare titoli Markdown (come #, ##, ###)
- Non usare linee divisorie (come ---, ***)
- Quando citi le parole esatte degli intervistati usa le virgolette cinesi 「」
- Puoi usare il **grassetto** per evidenziare parole chiave, ma non usare altre sintassi Markdown"""

        user_prompt = f"""Tema dell\'intervista: {interview_requirement}

Contenuto dell\'intervista:
{"".join(interview_texts)}

Genera un riassunto dell\'intervista."""

        try:
            summary = self.llm.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=800
            )
            return summary
            
        except Exception as e:
            logger.warning(f"Generazione del riassunto dell\'intervista non riuscita: {e}")
            # 降级：简单拼接
            return f"Sono stati intervistati in totale{len(interviews)} intervistati, tra cui: " + "、".join([i.agent_name for i in interviews])
