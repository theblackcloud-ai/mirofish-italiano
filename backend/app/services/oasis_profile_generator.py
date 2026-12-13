"""
Generatore di OASIS Agent Profile
Converte le entità dal grafo Zep nel formato Agent Profile richiesto dalla piattaforma di simulazione OASIS

Ottimizzazioni e miglioramenti:
1. Chiama la funzionalità di ricerca Zep per arricchire ulteriormente le informazioni del nodo
2. Ottimizza i prompt per generare personaggi molto dettagliati
3. Distingue tra entità individuali ed entità di gruppi astratti
"""

import json
import random
import time
from typing import Dict, Any, List, Optional
from dataclasses import dataclass, field
from datetime import datetime

from openai import OpenAI
from zep_cloud.client import Zep

from ..config import Config
from ..utils.logger import get_logger
from .zep_entity_reader import EntityNode, ZepEntityReader

logger = get_logger('mirofish.oasis_profile')


@dataclass
class OasisAgentProfile:
    """Struttura dati OASIS Agent Profile"""
    # 通用字段
    user_id: int
    user_name: str
    name: str
    bio: str
    persona: str
    
    # 可选字段 - Reddit风格
    karma: int = 1000
    
    # 可选字段 - Twitter风格
    friend_count: int = 100
    follower_count: int = 150
    statuses_count: int = 500
    
    # 额外人设信息
    age: Optional[int] = None
    gender: Optional[str] = None
    mbti: Optional[str] = None
    country: Optional[str] = None
    profession: Optional[str] = None
    interested_topics: List[str] = field(default_factory=list)
    
    # 来源实体信息
    source_entity_uuid: Optional[str] = None
    source_entity_type: Optional[str] = None
    
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d"))
    
    def to_reddit_format(self) -> Dict[str, Any]:
        """Converti nel formato della piattaforma Reddit"""
        profile = {
            "user_id": self.user_id,
            "username": self.user_name,  # OASIS 库要求字段名为 username（无下划线）
            "name": self.name,
            "bio": self.bio,
            "persona": self.persona,
            "karma": self.karma,
            "created_at": self.created_at,
        }
        
        # 添加额外人设信息（如果有）
        if self.age:
            profile["age"] = self.age
        if self.gender:
            profile["gender"] = self.gender
        if self.mbti:
            profile["mbti"] = self.mbti
        if self.country:
            profile["country"] = self.country
        if self.profession:
            profile["profession"] = self.profession
        if self.interested_topics:
            profile["interested_topics"] = self.interested_topics
        
        return profile
    
    def to_twitter_format(self) -> Dict[str, Any]:
        """Converti nel formato della piattaforma Twitter"""
        profile = {
            "user_id": self.user_id,
            "username": self.user_name,  # OASIS 库要求字段名为 username（无下划线）
            "name": self.name,
            "bio": self.bio,
            "persona": self.persona,
            "friend_count": self.friend_count,
            "follower_count": self.follower_count,
            "statuses_count": self.statuses_count,
            "created_at": self.created_at,
        }
        
        # 添加额外人设信息
        if self.age:
            profile["age"] = self.age
        if self.gender:
            profile["gender"] = self.gender
        if self.mbti:
            profile["mbti"] = self.mbti
        if self.country:
            profile["country"] = self.country
        if self.profession:
            profile["profession"] = self.profession
        if self.interested_topics:
            profile["interested_topics"] = self.interested_topics
        
        return profile
    
    def to_dict(self) -> Dict[str, Any]:
        """Converti nel formato dizionario completo"""
        return {
            "user_id": self.user_id,
            "user_name": self.user_name,
            "name": self.name,
            "bio": self.bio,
            "persona": self.persona,
            "karma": self.karma,
            "friend_count": self.friend_count,
            "follower_count": self.follower_count,
            "statuses_count": self.statuses_count,
            "age": self.age,
            "gender": self.gender,
            "mbti": self.mbti,
            "country": self.country,
            "profession": self.profession,
            "interested_topics": self.interested_topics,
            "source_entity_uuid": self.source_entity_uuid,
            "source_entity_type": self.source_entity_type,
            "created_at": self.created_at,
        }


class OasisProfileGenerator:
    """
    Generatore di OASIS Profile
    
    Converte le entità dal grafo Zep nell'Agent Profile richiesto dalla simulazione OASIS
    
    Caratteristiche di ottimizzazione:
    1. Chiama la funzionalità di ricerca del grafo Zep per ottenere un contesto più ricco
    2. Genera personaggi molto dettagliati (inclusi informazioni di base, esperienze professionali, tratti della personalità, comportamenti sui social media, ecc.)
    3. Distingue tra entità individuali ed entità di gruppi astratti
    """
    
    # MBTI类型列表
    MBTI_TYPES = [
        "INTJ", "INTP", "ENTJ", "ENTP",
        "INFJ", "INFP", "ENFJ", "ENFP",
        "ISTJ", "ISFJ", "ESTJ", "ESFJ",
        "ISTP", "ISFP", "ESTP", "ESFP"
    ]
    
    # 常见国家列表
    COUNTRIES = [
        "China", "US", "UK", "Japan", "Germany", "France", 
        "Canada", "Australia", "Brazil", "India", "South Korea"
    ]
    
    # 个人类型实体（需要生成具体人设）
    INDIVIDUAL_ENTITY_TYPES = [
        "student", "alumni", "professor", "person", "publicfigure", 
        "expert", "faculty", "official", "journalist", "activist"
    ]
    
    # 群体/机构类型实体（需要生成群体代表人设）
    GROUP_ENTITY_TYPES = [
        "university", "governmentagency", "organization", "ngo", 
        "mediaoutlet", "company", "institution", "group", "community"
    ]
    
    def __init__(
        self, 
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model_name: Optional[str] = None,
        zep_api_key: Optional[str] = None,
        graph_id: Optional[str] = None
    ):
        self.api_key = api_key or Config.LLM_API_KEY
        self.base_url = base_url or Config.LLM_BASE_URL
        self.model_name = model_name or Config.LLM_MODEL_NAME
        
        if not self.api_key:
            raise ValueError("LLM_API_KEY non configurata")
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url
        )
        
        # Zep客户端用于检索丰富上下文
        self.zep_api_key = zep_api_key or Config.ZEP_API_KEY
        self.zep_client = None
        self.graph_id = graph_id
        
        if self.zep_api_key:
            try:
                self.zep_client = Zep(api_key=self.zep_api_key)
            except Exception as e:
                logger.warning(f"Inizializzazione del client Zep non riuscita: {e}")
    
    def generate_profile_from_entity(
        self, 
        entity: EntityNode, 
        user_id: int,
        use_llm: bool = True
    ) -> OasisAgentProfile:
        """
        Genera OASIS Agent Profile da un'entità Zep
        
        Args:
            entity: Nodo entità Zep
            user_id: ID utente (per OASIS)
            use_llm: Se utilizzare LLM per generare un personaggio dettagliato
            
        Returns:
            OasisAgentProfile
        """
        entity_type = entity.get_entity_type() or "Entity"
        
        # 基础信息
        name = entity.name
        user_name = self._generate_username(name)
        
        # 构建上下文信息
        context = self._build_entity_context(entity)
        
        if use_llm:
            # 使用LLM生成详细人设
            profile_data = self._generate_profile_with_llm(
                entity_name=name,
                entity_type=entity_type,
                entity_summary=entity.summary,
                entity_attributes=entity.attributes,
                context=context
            )
        else:
            # 使用规则生成基础人设
            profile_data = self._generate_profile_rule_based(
                entity_name=name,
                entity_type=entity_type,
                entity_summary=entity.summary,
                entity_attributes=entity.attributes
            )
        
        return OasisAgentProfile(
            user_id=user_id,
            user_name=user_name,
            name=name,
            bio=profile_data.get("bio", f"{entity_type}: {name}"),
            persona=profile_data.get("persona", entity.summary or f"A {entity_type} named {name}."),
            karma=profile_data.get("karma", random.randint(500, 5000)),
            friend_count=profile_data.get("friend_count", random.randint(50, 500)),
            follower_count=profile_data.get("follower_count", random.randint(100, 1000)),
            statuses_count=profile_data.get("statuses_count", random.randint(100, 2000)),
            age=profile_data.get("age"),
            gender=profile_data.get("gender"),
            mbti=profile_data.get("mbti"),
            country=profile_data.get("country"),
            profession=profile_data.get("profession"),
            interested_topics=profile_data.get("interested_topics", []),
            source_entity_uuid=entity.uuid,
            source_entity_type=entity_type,
        )
    
    def _generate_username(self, name: str) -> str:
        """Genera nome utente"""
        # 移除特殊字符，转换为小写
        username = name.lower().replace(" ", "_")
        username = ''.join(c for c in username if c.isalnum() or c == '_')
        
        # 添加随机后缀避免重复
        suffix = random.randint(100, 999)
        return f"{username}_{suffix}"
    
    def _search_zep_for_entity(self, entity: EntityNode) -> Dict[str, Any]:
        """
        Utilizza la funzionalità di ricerca ibrida del grafo Zep per ottenere informazioni ricche relative all'entità
        
        Zep non dispone di un'interfaccia di ricerca ibrida integrata, è necessario cercare separatamente edges e nodes e poi unire i risultati.
        Utilizza richieste parallele per cercare contemporaneamente, migliorando l'efficienza.
        
        Args:
            entity: Oggetto nodo entità
            
        Returns:
            Dizionario contenente facts, node_summaries, context
        """
        import concurrent.futures
        
        if not self.zep_client:
            return {"facts": [], "node_summaries": [], "context": ""}
        
        entity_name = entity.name
        
        results = {
            "facts": [],
            "node_summaries": [],
            "context": ""
        }
        
        # 必须有graph_id才能进行搜索
        if not self.graph_id:
            logger.debug(f"Ricerca Zep saltata: graph_id non impostato")
            return results
        
        comprehensive_query = f"Informazioni su{entity_name}tutte le informazioni, attività, eventi, relazioni e contesto di"
        
        def search_edges():
            """Cerca edges (fatti/relazioni) - con meccanismo di retry"""
            max_retries = 3
            last_exception = None
            delay = 2.0
            
            for attempt in range(max_retries):
                try:
                    return self.zep_client.graph.search(
                        query=comprehensive_query,
                        graph_id=self.graph_id,
                        limit=30,
                        scope="edges",
                        reranker="rrf"
                    )
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        logger.debug(f"Ricerca per archi Zep tentativo {attempt + 1} non riuscito: {str(e)[:80]}, nuovo tentativo in corso...")
                        time.sleep(delay)
                        delay *= 2
                    else:
                        logger.debug(f"Ricerca per archi Zep in {max_retries}Fallito dopo {{x}} tentativi: {e}")
            return None
        
        def search_nodes():
            """Cerca nodes (riepiloghi delle entità) - con meccanismo di retry"""
            max_retries = 3
            last_exception = None
            delay = 2.0
            
            for attempt in range(max_retries):
                try:
                    return self.zep_client.graph.search(
                        query=comprehensive_query,
                        graph_id=self.graph_id,
                        limit=20,
                        scope="nodes",
                        reranker="rrf"
                    )
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        logger.debug(f"Ricerca per nodi Zep tentativo {attempt + 1} non riuscito: {str(e)[:80]}, nuovo tentativo in corso...")
                        time.sleep(delay)
                        delay *= 2
                    else:
                        logger.debug(f"Ricerca per nodi Zep in {max_retries}Fallito dopo {{x}} tentativi: {e}")
            return None
        
        try:
            # 并行执行edges和nodes搜索
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                edge_future = executor.submit(search_edges)
                node_future = executor.submit(search_nodes)
                
                # 获取结果
                edge_result = edge_future.result(timeout=30)
                node_result = node_future.result(timeout=30)
            
            # 处理边搜索结果
            all_facts = set()
            if edge_result and hasattr(edge_result, 'edges') and edge_result.edges:
                for edge in edge_result.edges:
                    if hasattr(edge, 'fact') and edge.fact:
                        all_facts.add(edge.fact)
            results["facts"] = list(all_facts)
            
            # 处理节点搜索结果
            all_summaries = set()
            if node_result and hasattr(node_result, 'nodes') and node_result.nodes:
                for node in node_result.nodes:
                    if hasattr(node, 'summary') and node.summary:
                        all_summaries.add(node.summary)
                    if hasattr(node, 'name') and node.name and node.name != entity_name:
                        all_summaries.add(f"Entità correlate: {node.name}")
            results["node_summaries"] = list(all_summaries)
            
            # 构建综合上下文
            context_parts = []
            if results["facts"]:
                context_parts.append("Informazioni sui fatti:\\n" + "\n".join(f"- {f}" for f in results["facts"][:20]))
            if results["node_summaries"]:
                context_parts.append("Entità correlate:\\n" + "\n".join(f"- {s}" for s in results["node_summaries"][:10]))
            results["context"] = "\n\n".join(context_parts)
            
            logger.info(f"Ricerca ibrida Zep completata: {entity_name}, ottenuti {len(results['facts'])} fatti, {len(results['node_summaries'])} nodi correlati")
            
        except concurrent.futures.TimeoutError:
            logger.warning(f"Timeout della ricerca Zep ({entity_name})")
        except Exception as e:
            logger.warning(f"Ricerca Zep non riuscita ({entity_name}): {e}")
        
        return results
    
    def _build_entity_context(self, entity: EntityNode) -> str:
        """
        Costruisce le informazioni di contesto complete dell'entità
        
        Include:
        1. Informazioni sugli edge dell'entità stessa (fatti)
        2. Informazioni dettagliate sui nodi associati
        3. Informazioni ricche recuperate dalla ricerca ibrida Zep
        """
        context_parts = []
        
        # 1. 添加实体属性信息
        if entity.attributes:
            attrs = []
            for key, value in entity.attributes.items():
                if value and str(value).strip():
                    attrs.append(f"- {key}: {value}")
            if attrs:
                context_parts.append("### Attributi dell'entità\\n" + "\n".join(attrs))
        
        # 2. 添加相关边信息（事实/关系）
        existing_facts = set()
        if entity.related_edges:
            relationships = []
            for edge in entity.related_edges:  # 不限制数量
                fact = edge.get("fact", "")
                edge_name = edge.get("edge_name", "")
                direction = edge.get("direction", "")
                
                if fact:
                    relationships.append(f"- {fact}")
                    existing_facts.add(fact)
                elif edge_name:
                    if direction == "outgoing":
                        relationships.append(f"- {entity.name} --[{edge_name}]--> (entità correlate)")
                    else:
                        relationships.append(f"- (entità correlate) --[{edge_name}]--> {entity.name}")
            
            if relationships:
                context_parts.append("### Fatti e relazioni correlate\\n" + "\n".join(relationships))
        
        # 3. 添加关联节点的详细信息
        if entity.related_nodes:
            related_info = []
            for node in entity.related_nodes:  # 不限制数量
                node_name = node.get("name", "")
                node_labels = node.get("labels", [])
                node_summary = node.get("summary", "")
                
                # 过滤掉默认标签
                custom_labels = [l for l in node_labels if l not in ["Entity", "Node"]]
                label_str = f" ({', '.join(custom_labels)})" if custom_labels else ""
                
                if node_summary:
                    related_info.append(f"- **{node_name}**{label_str}: {node_summary}")
                else:
                    related_info.append(f"- **{node_name}**{label_str}")
            
            if related_info:
                context_parts.append("### Informazioni sulle entità associate\\n" + "\n".join(related_info))
        
        # 4. 使用Zep混合检索获取更丰富的信息
        zep_results = self._search_zep_for_entity(entity)
        
        if zep_results.get("facts"):
            # 去重：排除已存在的事实
            new_facts = [f for f in zep_results["facts"] if f not in existing_facts]
            if new_facts:
                context_parts.append("### Informazioni sui fatti recuperate da Zep\\n" + "\n".join(f"- {f}" for f in new_facts[:15]))
        
        if zep_results.get("node_summaries"):
            context_parts.append("### Nodi correlati recuperati da Zep\\n" + "\n".join(f"- {s}" for s in zep_results["node_summaries"][:10]))
        
        return "\n\n".join(context_parts)
    
    def _is_individual_entity(self, entity_type: str) -> bool:
        """Determina se l'entità è di tipo individuale"""
        return entity_type.lower() in self.INDIVIDUAL_ENTITY_TYPES
    
    def _is_group_entity(self, entity_type: str) -> bool:
        """Determina se l'entità è di tipo gruppo/istituzione"""
        return entity_type.lower() in self.GROUP_ENTITY_TYPES
    
    def _generate_profile_with_llm(
        self,
        entity_name: str,
        entity_type: str,
        entity_summary: str,
        entity_attributes: Dict[str, Any],
        context: str
    ) -> Dict[str, Any]:
        """
        Usa LLM per generare un profilo personale molto dettagliato
        
        Distingui in base al tipo di entità:
        - Entità individuale: genera una specifica impostazione del personaggio
        - Entità gruppo/istituzione: genera l'impostazione di un account rappresentativo
        """
        
        is_individual = self._is_individual_entity(entity_type)
        
        if is_individual:
            prompt = self._build_individual_persona_prompt(
                entity_name, entity_type, entity_summary, entity_attributes, context
            )
        else:
            prompt = self._build_group_persona_prompt(
                entity_name, entity_type, entity_summary, entity_attributes, context
            )

        # 尝试多次生成，直到成功或达到最大重试次数
        max_attempts = 3
        last_error = None
        
        for attempt in range(max_attempts):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": self._get_system_prompt(is_individual)},
                        {"role": "user", "content": prompt}
                    ],
                    response_format={"type": "json_object"},
                    temperature=0.7 - (attempt * 0.1)  # 每次重试降低温度
                    # 不设置max_tokens，让LLM自由发挥
                )
                
                content = response.choices[0].message.content
                
                # 检查是否被截断（finish_reason不是'stop'）
                finish_reason = response.choices[0].finish_reason
                if finish_reason == 'length':
                    logger.warning(f"Output LLM troncato (tentativo {attempt+1}), tentativo di riparazione...")
                    content = self._fix_truncated_json(content)
                
                # 尝试解析JSON
                try:
                    result = json.loads(content)
                    
                    # 验证必需字段
                    if "bio" not in result or not result["bio"]:
                        result["bio"] = entity_summary[:200] if entity_summary else f"{entity_type}: {entity_name}"
                    if "persona" not in result or not result["persona"]:
                        result["persona"] = entity_summary or f"{entity_name}è un{entity_type}。"
                    
                    return result
                    
                except json.JSONDecodeError as je:
                    logger.warning(f"Analisi JSON fallita (tentativo {attempt+1}): {str(je)[:80]}")
                    
                    # 尝试修复JSON
                    result = self._try_fix_json(content, entity_name, entity_type, entity_summary)
                    if result.get("_fixed"):
                        del result["_fixed"]
                        return result
                    
                    last_error = je
                    
            except Exception as e:
                logger.warning(f"Chiamata LLM fallita (tentativo {attempt+1}): {str(e)[:80]}")
                last_error = e
                import time
                time.sleep(1 * (attempt + 1))  # 指数退避
        
        logger.warning(f"Generazione del personaggio LLM fallita ({max_attempts}tentativi): {last_error}, utilizzo della generazione basata su regole")
        return self._generate_profile_rule_based(
            entity_name, entity_type, entity_summary, entity_attributes
        )
    
    def _fix_truncated_json(self, content: str) -> str:
        """Ripara il JSON troncato (output troncato dal limite max_tokens)"""
        import re
        
        # 如果JSON被截断，尝试闭合它
        content = content.strip()
        
        # 计算未闭合的括号
        open_braces = content.count('{') - content.count('}')
        open_brackets = content.count('[') - content.count(']')
        
        # 检查是否有未闭合的字符串
        # 简单检查：如果最后一个引号后没有逗号或闭合括号，可能是字符串被截断
        if content and content[-1] not in '",}]':
            # 尝试闭合字符串
            content += '"'
        
        # 闭合括号
        content += ']' * open_brackets
        content += '}' * open_braces
        
        return content
    
    def _try_fix_json(self, content: str, entity_name: str, entity_type: str, entity_summary: str = "") -> Dict[str, Any]:
        """Tenta di riparare il JSON danneggiato"""
        import re
        
        # 1. 首先尝试修复被截断的情况
        content = self._fix_truncated_json(content)
        
        # 2. 尝试提取JSON部分
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            json_str = json_match.group()
            
            # 3. 处理字符串中的换行符问题
            # 找到所有字符串值并替换其中的换行符
            def fix_string_newlines(match):
                s = match.group(0)
                # 替换字符串内的实际换行符为空格
                s = s.replace('\n', ' ').replace('\r', ' ')
                # 替换多余空格
                s = re.sub(r'\s+', ' ', s)
                return s
            
            # 匹配JSON字符串值
            json_str = re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', fix_string_newlines, json_str)
            
            # 4. 尝试解析
            try:
                result = json.loads(json_str)
                result["_fixed"] = True
                return result
            except json.JSONDecodeError as e:
                # 5. 如果还是失败，尝试更激进的修复
                try:
                    # 移除所有控制字符
                    json_str = re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', json_str)
                    # 替换所有连续空白
                    json_str = re.sub(r'\s+', ' ', json_str)
                    result = json.loads(json_str)
                    result["_fixed"] = True
                    return result
                except:
                    pass
        
        # 6. 尝试从内容中提取部分信息
        bio_match = re.search(r'"bio"\s*:\s*"([^"]*)"', content)
        persona_match = re.search(r'"persona"\s*:\s*"([^"]*)', content)  # 可能被截断
        
        bio = bio_match.group(1) if bio_match else (entity_summary[:200] if entity_summary else f"{entity_type}: {entity_name}")
        persona = persona_match.group(1) if persona_match else (entity_summary or f"{entity_name}è un{entity_type}。")
        
        # 如果提取到了有意义的内容，标记为已修复
        if bio_match or persona_match:
            logger.info(f"Estratte informazioni parziali dal JSON danneggiato")
            return {
                "bio": bio,
                "persona": persona,
                "_fixed": True
            }
        
        # 7. 完全失败，返回基础结构
        logger.warning(f"Riparazione JSON fallita, restituzione della struttura di base")
        return {
            "bio": entity_summary[:200] if entity_summary else f"{entity_type}: {entity_name}",
            "persona": entity_summary or f"{entity_name}è un{entity_type}。"
        }
    
    def _get_system_prompt(self, is_individual: bool) -> str:
        """Ottieni il prompt di sistema"""
        base_prompt = "Sei un esperto nella generazione di profili utente per social media. Genera profili dettagliati e realistici per la simulazione dell'opinione pubblica, riproducendo il più possibile la situazione reale esistente. Devi restituire un formato JSON valido, tutti i valori stringa non devono contenere caratteri di nuova riga non escapati. Usa il cinese."
        return base_prompt
    
    def _build_individual_persona_prompt(
        self,
        entity_name: str,
        entity_type: str,
        entity_summary: str,
        entity_attributes: Dict[str, Any],
        context: str
    ) -> str:
        """Costruisci il prompt dettagliato del profilo per entità individuale"""
        
        attrs_str = json.dumps(entity_attributes, ensure_ascii=False) if entity_attributes else "Nessuno"
        context_str = context[:3000] if context else "Nessun contesto aggiuntivo"
        
        return f"""Genera un profilo utente dettagliato per i social media per l'entità, riproducendo il più possibile la situazione reale esistente.

Nome entità: {entity_name}
Tipo entità: {entity_type}
Riepilogo entità: {entity_summary}
Attributi entità: {attrs_str}

Informazioni di contesto:
{context_str}

Genera un JSON contenente i seguenti campi:

1. bio: biografia per i social media, 200 caratteri
2. persona: descrizione dettagliata del personaggio (2000 caratteri di testo puro), deve includere:
   - Informazioni di base (età, professione, formazione, luogo di residenza)
   - Background personale (esperienze importanti, legame con l'evento, relazioni sociali)
   - Tratti caratteriali (tipo MBTI, personalità centrale, modalità di espressione emotiva)
   - Comportamento sui social media (frequenza di pubblicazione, preferenze di contenuto, stile di interazione, caratteristiche linguistiche)
   - Posizioni e opinioni (atteggiamento verso l'argomento, contenuti che potrebbero irritarlo/commuoverlo)
   - Caratteristiche uniche (tormentoni, esperienze speciali, hobby personali)
   - Memoria personale (parte importante del personaggio, deve presentare il legame di questo individuo con l'evento, nonché le azioni e reazioni già compiute da questo individuo nell'evento)
3. age: età in cifre (deve essere un numero intero)
4. gender: genere, deve essere in inglese: "male" o "female"
5. mbti: tipo MBTI (es. INTJ, ENFP, ecc.)
6. country: paese (in cinese, es. "Cina")
7. profession: professione
8. interested_topics: array di argomenti di interesse

Importante:
- Tutti i valori dei campi devono essere stringhe o numeri, non usare caratteri di nuova riga
- persona deve essere una descrizione testuale coerente
- Usa il cinese (tranne il campo gender che deve usare l'inglese male/female)
- Il contenuto deve essere coerente con le informazioni dell'entità
- age deve essere un numero intero valido, gender deve essere "male" o "female"
"""

    def _build_group_persona_prompt(
        self,
        entity_name: str,
        entity_type: str,
        entity_summary: str,
        entity_attributes: Dict[str, Any],
        context: str
    ) -> str:
        """Costruisci il prompt dettagliato del profilo per entità gruppo/istituzione"""
        
        attrs_str = json.dumps(entity_attributes, ensure_ascii=False) if entity_attributes else "Nessuno"
        context_str = context[:3000] if context else "Nessun contesto aggiuntivo"
        
        return f"""Genera un'impostazione dettagliata dell'account social media per un'entità istituzionale/di gruppo, riproducendo il più possibile la situazione reale esistente.

Nome entità: {entity_name}
Tipo entità: {entity_type}
Riepilogo entità: {entity_summary}
Attributi entità: {attrs_str}

Informazioni di contesto:
{context_str}

Genera un JSON contenente i seguenti campi:

1. bio: presentazione dell'account ufficiale, 200 caratteri, professionale e appropriata
2. persona: descrizione dettagliata dell'impostazione dell'account (2000 caratteri di testo puro), deve includere:
   - Informazioni di base dell'istituzione (denominazione ufficiale, natura dell'istituzione, contesto di fondazione, funzioni principali)
   - Posizionamento dell'account (tipo di account, pubblico di riferimento, funzione principale)
   - Stile di comunicazione (caratteristiche linguistiche, espressioni comuni, argomenti tabù)
   - Caratteristiche dei contenuti pubblicati (tipi di contenuto, frequenza di pubblicazione, fasce orarie di attività)
   - Posizioni e atteggiamenti (posizione ufficiale sugli argomenti centrali, modalità di gestione delle controversie)
   - Note speciali (profilo del gruppo rappresentato, abitudini operative)
   - Memoria istituzionale (parte importante del personaggio dell'istituzione, deve presentare il legame di questa istituzione con l'evento, nonché le azioni e reazioni già compiute da questa istituzione nell'evento)
3. age: valore fisso 30 (età virtuale dell'account istituzionale)
4. gender: valore fisso "other" (l'account istituzionale usa other per indicare non personale)
5. mbti: tipo MBTI, usato per descrivere lo stile dell'account, ad es. ISTJ rappresenta rigoroso e conservatore
6. country: paese (in cinese, es. "Cina")
7. profession: descrizione della funzione istituzionale
8. interested_topics: array di ambiti di interesse

Importante:
- Tutti i valori dei campi devono essere stringhe o numeri, valori null non consentiti
- persona deve essere una descrizione testuale coerente, non usare caratteri di nuova riga
- Usa il cinese (tranne il campo gender che deve usare l'inglese "other")
- age deve essere il numero intero 30, gender deve essere la stringa "other"
- La comunicazione dell'account istituzionale deve essere conforme al posizionamento della sua identità"""
    
    def _generate_profile_rule_based(
        self,
        entity_name: str,
        entity_type: str,
        entity_summary: str,
        entity_attributes: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Genera il profilo di base usando le regole"""
        
        # 根据实体类型生成不同的人设
        entity_type_lower = entity_type.lower()
        
        if entity_type_lower in ["student", "alumni"]:
            return {
                "bio": f"{entity_type} with interests in academics and social issues.",
                "persona": f"{entity_name} is a {entity_type.lower()} who is actively engaged in academic and social discussions. They enjoy sharing perspectives and connecting with peers.",
                "age": random.randint(18, 30),
                "gender": random.choice(["male", "female"]),
                "mbti": random.choice(self.MBTI_TYPES),
                "country": random.choice(self.COUNTRIES),
                "profession": "Student",
                "interested_topics": ["Education", "Social Issues", "Technology"],
            }
        
        elif entity_type_lower in ["publicfigure", "expert", "faculty"]:
            return {
                "bio": f"Expert and thought leader in their field.",
                "persona": f"{entity_name} is a recognized {entity_type.lower()} who shares insights and opinions on important matters. They are known for their expertise and influence in public discourse.",
                "age": random.randint(35, 60),
                "gender": random.choice(["male", "female"]),
                "mbti": random.choice(["ENTJ", "INTJ", "ENTP", "INTP"]),
                "country": random.choice(self.COUNTRIES),
                "profession": entity_attributes.get("occupation", "Expert"),
                "interested_topics": ["Politics", "Economics", "Culture & Society"],
            }
        
        elif entity_type_lower in ["mediaoutlet", "socialmediaplatform"]:
            return {
                "bio": f"Official account for {entity_name}. News and updates.",
                "persona": f"{entity_name} is a media entity that reports news and facilitates public discourse. The account shares timely updates and engages with the audience on current events.",
                "age": 30,  # 机构虚拟年龄
                "gender": "other",  # 机构使用other
                "mbti": "ISTJ",  # 机构风格：严谨保守
                "country": "Cina",
                "profession": "Media",
                "interested_topics": ["General News", "Current Events", "Public Affairs"],
            }
        
        elif entity_type_lower in ["university", "governmentagency", "ngo", "organization"]:
            return {
                "bio": f"Official account of {entity_name}.",
                "persona": f"{entity_name} is an institutional entity that communicates official positions, announcements, and engages with stakeholders on relevant matters.",
                "age": 30,  # 机构虚拟年龄
                "gender": "other",  # 机构使用other
                "mbti": "ISTJ",  # 机构风格：严谨保守
                "country": "Cina",
                "profession": entity_type,
                "interested_topics": ["Public Policy", "Community", "Official Announcements"],
            }
        
        else:
            # 默认人设
            return {
                "bio": entity_summary[:150] if entity_summary else f"{entity_type}: {entity_name}",
                "persona": entity_summary or f"{entity_name} is a {entity_type.lower()} participating in social discussions.",
                "age": random.randint(25, 50),
                "gender": random.choice(["male", "female"]),
                "mbti": random.choice(self.MBTI_TYPES),
                "country": random.choice(self.COUNTRIES),
                "profession": entity_type,
                "interested_topics": ["General", "Social Issues"],
            }
    
    def set_graph_id(self, graph_id: str):
        """Imposta l'ID del grafo per la ricerca Zep"""
        self.graph_id = graph_id
    
    def generate_profiles_from_entities(
        self,
        entities: List[EntityNode],
        use_llm: bool = True,
        progress_callback: Optional[callable] = None,
        graph_id: Optional[str] = None,
        parallel_count: int = 5,
        realtime_output_path: Optional[str] = None,
        output_platform: str = "reddit"
    ) -> List[OasisAgentProfile]:
        """
        Genera in batch Agent Profile dalle entità (supporta la generazione parallela)
        
        Args:
            entities: elenco delle entità
            use_llm: se usare LLM per generare profili dettagliati
            progress_callback: funzione di callback per il progresso (current, total, message)
            graph_id: ID del grafo, usato per la ricerca Zep per ottenere un contesto più ricco
            parallel_count: numero di generazioni parallele, predefinito 5
            realtime_output_path: percorso del file per la scrittura in tempo reale (se fornito, scrive ogni volta che ne viene generato uno)
            output_platform: formato della piattaforma di output ("reddit" o "twitter")
            
        Returns:
            elenco di Agent Profile
        """
        import concurrent.futures
        from threading import Lock
        
        # 设置graph_id用于Zep检索
        if graph_id:
            self.graph_id = graph_id
        
        total = len(entities)
        profiles = [None] * total  # 预分配列表保持顺序
        completed_count = [0]  # 使用列表以便在闭包中修改
        lock = Lock()
        
        # 实时写入文件的辅助函数
        def save_profiles_realtime():
            """Salva in tempo reale i profili generati nel file"""
            if not realtime_output_path:
                return
            
            with lock:
                # 过滤出已生成的 profiles
                existing_profiles = [p for p in profiles if p is not None]
                if not existing_profiles:
                    return
                
                try:
                    if output_platform == "reddit":
                        # Reddit JSON 格式
                        profiles_data = [p.to_reddit_format() for p in existing_profiles]
                        with open(realtime_output_path, 'w', encoding='utf-8') as f:
                            json.dump(profiles_data, f, ensure_ascii=False, indent=2)
                    else:
                        # Twitter CSV 格式
                        import csv
                        profiles_data = [p.to_twitter_format() for p in existing_profiles]
                        if profiles_data:
                            fieldnames = list(profiles_data[0].keys())
                            with open(realtime_output_path, 'w', encoding='utf-8', newline='') as f:
                                writer = csv.DictWriter(f, fieldnames=fieldnames)
                                writer.writeheader()
                                writer.writerows(profiles_data)
                except Exception as e:
                    logger.warning(f"Salvataggio in tempo reale dei profili fallito: {e}")
        
        def generate_single_profile(idx: int, entity: EntityNode) -> tuple:
            """Funzione di lavoro per generare un singolo profilo"""
            entity_type = entity.get_entity_type() or "Entity"
            
            try:
                profile = self.generate_profile_from_entity(
                    entity=entity,
                    user_id=idx,
                    use_llm=use_llm
                )
                
                # 实时输出生成的人设到控制台和日志
                self._print_generated_profile(entity.name, entity_type, profile)
                
                return idx, profile, None
                
            except Exception as e:
                logger.error(f"Generazione dell'entità {entity.name} personaggio fallita: {str(e)}")
                # 创建一个基础profile
                fallback_profile = OasisAgentProfile(
                    user_id=idx,
                    user_name=self._generate_username(entity.name),
                    name=entity.name,
                    bio=f"{entity_type}: {entity.name}",
                    persona=entity.summary or f"A participant in social discussions.",
                    source_entity_uuid=entity.uuid,
                    source_entity_type=entity_type,
                )
                return idx, fallback_profile, str(e)
        
        logger.info(f"Avvio della generazione parallela di {total} profili Agent (parallelismo: {parallel_count}）...")
        print(f"\n{'='*60}")
        print(f"Avvio della generazione dei profili Agent - totale {total} entità, parallelismo: {parallel_count}")
        print(f"{'='*60}\n")
        
        # 使用线程池并行执行
        with concurrent.futures.ThreadPoolExecutor(max_workers=parallel_count) as executor:
            # 提交所有任务
            future_to_entity = {
                executor.submit(generate_single_profile, idx, entity): (idx, entity)
                for idx, entity in enumerate(entities)
            }
            
            # 收集结果
            for future in concurrent.futures.as_completed(future_to_entity):
                idx, entity = future_to_entity[future]
                entity_type = entity.get_entity_type() or "Entity"
                
                try:
                    result_idx, profile, error = future.result()
                    profiles[result_idx] = profile
                    
                    with lock:
                        completed_count[0] += 1
                        current = completed_count[0]
                    
                    # 实时写入文件
                    save_profiles_realtime()
                    
                    if progress_callback:
                        progress_callback(
                            current, 
                            total, 
                            f"Completato {current}/{total}: {entity.name}（{entity_type}）"
                        )
                    
                    if error:
                        logger.warning(f"[{current}/{total}] {entity.name} Utilizzo del profilo di riserva: {error}")
                    else:
                        logger.info(f"[{current}/{total}] Profilo generato con successo: {entity.name} ({entity_type})")
                        
                except Exception as e:
                    logger.error(f"Elaborazione dell'entità {entity.name} eccezione rilevata: {str(e)}")
                    with lock:
                        completed_count[0] += 1
                    profiles[idx] = OasisAgentProfile(
                        user_id=idx,
                        user_name=self._generate_username(entity.name),
                        name=entity.name,
                        bio=f"{entity_type}: {entity.name}",
                        persona=entity.summary or "A participant in social discussions.",
                        source_entity_uuid=entity.uuid,
                        source_entity_type=entity_type,
                    )
                    # 实时写入文件（即使是备用人设）
                    save_profiles_realtime()
        
        print(f"\n{'='*60}")
        print(f"Generazione dei profili completata! Totale generati {len([p for p in profiles if p])} Agent")
        print(f"{'='*60}\n")
        
        return profiles
    
    def _print_generated_profile(self, entity_name: str, entity_type: str, profile: OasisAgentProfile):
        """Output in tempo reale del profilo generato alla console (contenuto completo, senza troncamento)"""
        separator = "-" * 70
        
        # 构建完整输出内容（不截断）
        topics_str = ', '.join(profile.interested_topics) if profile.interested_topics else 'Nessuno'
        
        output_lines = [
            f"\n{separator}",
            f"[Generato] {entity_name} ({entity_type})",
            f"{separator}",
            f"Nome utente: {profile.user_name}",
            f"",
            f"【Introduzione】",
            f"{profile.bio}",
            f"",
            f"【Profilo dettagliato】",
            f"{profile.persona}",
            f"",
            f"【Attributi di base】",
            f"Età: {profile.age} | Genere: {profile.gender} | MBTI: {profile.mbti}",
            f"Professione: {profile.profession} | Paese: {profile.country}",
            f"Argomenti di interesse: {topics_str}",
            separator
        ]
        
        output = "\n".join(output_lines)
        
        # 只输出到控制台（避免重复，logger不再输出完整内容）
        print(output)
    
    def save_profiles(
        self,
        profiles: List[OasisAgentProfile],
        file_path: str,
        platform: str = "reddit"
    ):
        """
        Salva il Profile nel file (scegli il formato corretto in base alla piattaforma)
        
        Requisiti del formato della piattaforma OASIS:
        - Twitter: formato CSV
        - Reddit: formato JSON
        
        Args:
            profiles: elenco dei Profile
            file_path: percorso del file
            platform: tipo di piattaforma ("reddit" o "twitter")
        """
        if platform == "twitter":
            self._save_twitter_csv(profiles, file_path)
        else:
            self._save_reddit_json(profiles, file_path)
    
    def _save_twitter_csv(self, profiles: List[OasisAgentProfile], file_path: str):
        """
        Salva il Twitter Profile in formato CSV (conforme ai requisiti ufficiali OASIS)
        
        Campi CSV richiesti da OASIS Twitter:
        - user_id: ID utente (a partire da 0 in base all'ordine del CSV)
        - name: nome reale dell'utente
        - username: nome utente nel sistema
        - user_char: descrizione dettagliata del profilo (iniettata nel prompt di sistema LLM, guida il comportamento dell'Agent)
        - description: breve biografia pubblica (visualizzata nella pagina del profilo utente)
        
        Differenza tra user_char e description:
        - user_char: uso interno, prompt di sistema LLM, determina come l'Agent pensa e agisce
        - description: visualizzazione esterna, biografia visibile agli altri utenti
        """
        import csv
        
        # 确保文件扩展名是.csv
        if not file_path.endswith('.csv'):
            file_path = file_path.replace('.json', '.csv')
        
        with open(file_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 写入OASIS要求的表头
            headers = ['user_id', 'name', 'username', 'user_char', 'description']
            writer.writerow(headers)
            
            # 写入数据行
            for idx, profile in enumerate(profiles):
                # user_char: 完整人设（bio + persona），用于LLM系统提示
                user_char = profile.bio
                if profile.persona and profile.persona != profile.bio:
                    user_char = f"{profile.bio} {profile.persona}"
                # 处理换行符（CSV中用空格替代）
                user_char = user_char.replace('\n', ' ').replace('\r', ' ')
                
                # description: 简短简介，用于外部显示
                description = profile.bio.replace('\n', ' ').replace('\r', ' ')
                
                row = [
                    idx,                    # user_id: 从0开始的顺序ID
                    profile.name,           # name: 真实姓名
                    profile.user_name,      # username: 用户名
                    user_char,              # user_char: 完整人设（内部LLM使用）
                    description             # description: 简短简介（外部显示）
                ]
                writer.writerow(row)
        
        logger.info(f"Salvati {len(profiles)} profili Twitter in {file_path} (formato OASIS CSV)")
    
    def _normalize_gender(self, gender: Optional[str]) -> str:
        """
        Normalizza il campo gender nel formato inglese richiesto da OASIS
        
        OASIS richiede: male, female, other
        """
        if not gender:
            return "other"
        
        gender_lower = gender.lower().strip()
        
        # 中文映射
        gender_map = {
            "Maschio": "male",
            "Femmina": "female",
            "Istituzione": "other",
            "Altro": "other",
            # 英文已有
            "male": "male",
            "female": "female",
            "other": "other",
        }
        
        return gender_map.get(gender_lower, "other")
    
    def _save_reddit_json(self, profiles: List[OasisAgentProfile], file_path: str):
        """
        Salva il profilo Reddit in formato JSON
        
        Usa un formato coerente con to_reddit_format() per garantire che OASIS possa leggerlo correttamente.
        Deve includere il campo user_id, che è fondamentale per la corrispondenza in OASIS agent_graph.get_agent()!
        
        Campi obbligatori:
        - user_id: ID utente (intero, usato per corrispondere a poster_agent_id in initial_posts)
        - username: nome utente
        - name: nome visualizzato
        - bio: biografia
        - persona: persona dettagliata
        - age: età (intero)
        - gender: "male", "female" o "other"
        - mbti: tipo MBTI
        - country: paese
        """
        data = []
        for idx, profile in enumerate(profiles):
            # 使用与 to_reddit_format() 一致的格式
            item = {
                "user_id": profile.user_id if profile.user_id is not None else idx,  # 关键：必须包含 user_id
                "username": profile.user_name,
                "name": profile.name,
                "bio": profile.bio[:150] if profile.bio else f"{profile.name}",
                "persona": profile.persona or f"{profile.name} is a participant in social discussions.",
                "karma": profile.karma if profile.karma else 1000,
                "created_at": profile.created_at,
                # OASIS必需字段 - 确保都有默认值
                "age": profile.age if profile.age else 30,
                "gender": self._normalize_gender(profile.gender),
                "mbti": profile.mbti if profile.mbti else "ISTJ",
                "country": profile.country if profile.country else "Cina",
            }
            
            # 可选字段
            if profile.profession:
                item["profession"] = profile.profession
            if profile.interested_topics:
                item["interested_topics"] = profile.interested_topics
            
            data.append(item)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Salvati {len(profiles)} profili Reddit in {file_path} (formato JSON, include il campo user_id)")
    
    # 保留旧方法名作为别名，保持向后兼容
    def save_profiles_to_json(
        self,
        profiles: List[OasisAgentProfile],
        file_path: str,
        platform: str = "reddit"
    ):
        """[Deprecato] Usa il metodo save_profiles()"""
        logger.warning("save_profiles_to_json è deprecato, usa il metodo save_profiles")
        self.save_profiles(profiles, file_path, platform)

