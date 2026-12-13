"""
Servizio di aggiornamento della memoria del grafo Zep
Aggiorna dinamicamente nel grafo Zep le attività degli Agent nella simulazione
"""

import os
import time
import threading
import json
from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass
from datetime import datetime
from queue import Queue, Empty

from zep_cloud.client import Zep

from ..config import Config
from ..utils.logger import get_logger

logger = get_logger('mirofish.zep_graph_memory_updater')


@dataclass
class AgentActivity:
    """Registro delle attività dell'Agent"""
    platform: str           # twitter / reddit
    agent_id: int
    agent_name: str
    action_type: str        # CREATE_POST, LIKE_POST, etc.
    action_args: Dict[str, Any]
    round_num: int
    timestamp: str
    
    def to_episode_text(self) -> str:
        """
        Converte le attività in una descrizione testuale inviabile a Zep
        
        Utilizza un formato descrittivo in linguaggio naturale, così che Zep possa estrarne entità e relazioni
        Non aggiunge prefissi relativi alla simulazione, per evitare aggiornamenti fuorvianti del grafo
        """
        # 根据不同的动作类型生成不同的描述
        action_descriptions = {
            "CREATE_POST": self._describe_create_post,
            "LIKE_POST": self._describe_like_post,
            "DISLIKE_POST": self._describe_dislike_post,
            "REPOST": self._describe_repost,
            "QUOTE_POST": self._describe_quote_post,
            "FOLLOW": self._describe_follow,
            "CREATE_COMMENT": self._describe_create_comment,
            "LIKE_COMMENT": self._describe_like_comment,
            "DISLIKE_COMMENT": self._describe_dislike_comment,
            "SEARCH_POSTS": self._describe_search,
            "SEARCH_USER": self._describe_search_user,
            "MUTE": self._describe_mute,
        }
        
        describe_func = action_descriptions.get(self.action_type, self._describe_generic)
        description = describe_func()
        
        # 直接返回 "agent名称: 活动描述" 格式，不添加模拟前缀
        return f"{self.agent_name}: {description}"
    
    def _describe_create_post(self) -> str:
        content = self.action_args.get("content", "")
        if content:
            return f"Ha pubblicato un post: «{content}」"
        return "Ha pubblicato un post"
    
    def _describe_like_post(self) -> str:
        """Mi piace a un post - include il testo originale del post e le informazioni sull'autore"""
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")
        
        if post_content and post_author:
            return f"ha messo mi piace a{post_author}del post: «{post_content}」"
        elif post_content:
            return f"ha messo mi piace a un post: «{post_content}」"
        elif post_author:
            return f"ha messo mi piace a{post_author}di un post"
        return "Ha messo mi piace a un post"
    
    def _describe_dislike_post(self) -> str:
        """Non mi piace a un post - include il testo originale del post e le informazioni sull'autore"""
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")
        
        if post_content and post_author:
            return f"ha messo non mi piace a{post_author}del post: «{post_content}」"
        elif post_content:
            return f"ha messo non mi piace a un post: «{post_content}」"
        elif post_author:
            return f"ha messo non mi piace a{post_author}di un post"
        return "Ha messo non mi piace a un post"
    
    def _describe_repost(self) -> str:
        """Ripubblicazione di un post - include il contenuto del post originale e le informazioni sull'autore"""
        original_content = self.action_args.get("original_content", "")
        original_author = self.action_args.get("original_author_name", "")
        
        if original_content and original_author:
            return f"ha ripubblicato{original_author}del post: «{original_content}」"
        elif original_content:
            return f"ha ripubblicato un post: «{original_content}」"
        elif original_author:
            return f"ha ripubblicato{original_author}di un post"
        return "Ha ripubblicato un post"
    
    def _describe_quote_post(self) -> str:
        """Citazione di un post - include il contenuto del post originale, le informazioni sull'autore e il commento di citazione"""
        original_content = self.action_args.get("original_content", "")
        original_author = self.action_args.get("original_author_name", "")
        quote_content = self.action_args.get("quote_content", "") or self.action_args.get("content", "")
        
        base = ""
        if original_content and original_author:
            base = f"ha citato{original_author}del post «{original_content}」"
        elif original_content:
            base = f"ha citato un post «{original_content}」"
        elif original_author:
            base = f"ha citato{original_author}di un post"
        else:
            base = "Ha citato un post"
        
        if quote_content:
            base += f", e ha commentato: «{quote_content}」"
        return base
    
    def _describe_follow(self) -> str:
        """Segue un utente - include il nome dell'utente seguito"""
        target_user_name = self.action_args.get("target_user_name", "")
        
        if target_user_name:
            return f"ha seguito l'utente «{target_user_name}」"
        return "Ha seguito un utente"
    
    def _describe_create_comment(self) -> str:
        """Pubblicazione di un commento - include il contenuto del commento e le informazioni sul post commentato"""
        content = self.action_args.get("content", "")
        post_content = self.action_args.get("post_content", "")
        post_author = self.action_args.get("post_author_name", "")
        
        if content:
            if post_content and post_author:
                return f"in{post_author}del post «{post_content}» ha commentato: «{content}」"
            elif post_content:
                return f"nel post «{post_content}» ha commentato: «{content}」"
            elif post_author:
                return f"in{post_author}ha commentato sotto il post: «{content}」"
            return f"ha commentato: «{content}」"
        return "Ha pubblicato un commento"
    
    def _describe_like_comment(self) -> str:
        """Mi piace a un commento - include il contenuto del commento e le informazioni sull'autore"""
        comment_content = self.action_args.get("comment_content", "")
        comment_author = self.action_args.get("comment_author_name", "")
        
        if comment_content and comment_author:
            return f"ha messo mi piace a{comment_author}del commento: «{comment_content}」"
        elif comment_content:
            return f"Ha messo mi piace a un commento: «{comment_content}」"
        elif comment_author:
            return f"ha messo mi piace a{comment_author}un commento di"
        return "Ha messo mi piace a un commento"
    
    def _describe_dislike_comment(self) -> str:
        """Non mi piace a un commento - include il contenuto del commento e le informazioni sull'autore"""
        comment_content = self.action_args.get("comment_content", "")
        comment_author = self.action_args.get("comment_author_name", "")
        
        if comment_content and comment_author:
            return f"ha messo non mi piace a{comment_author}del commento: «{comment_content}」"
        elif comment_content:
            return f"Ha messo non mi piace a un commento: «{comment_content}」"
        elif comment_author:
            return f"ha messo non mi piace a{comment_author}un commento di"
        return "Ha messo non mi piace a un commento"
    
    def _describe_search(self) -> str:
        """Cerca post - include la parola chiave di ricerca"""
        query = self.action_args.get("query", "") or self.action_args.get("keyword", "")
        return f"Ha cercato «{query}」" if query else "ha effettuato una ricerca"
    
    def _describe_search_user(self) -> str:
        """Cerca utenti - include la parola chiave di ricerca"""
        query = self.action_args.get("query", "") or self.action_args.get("username", "")
        return f"Ha cercato l'utente «{query}」" if query else "ha cercato utenti"
    
    def _describe_mute(self) -> str:
        """Blocca utente - include il nome dell'utente bloccato"""
        target_user_name = self.action_args.get("target_user_name", "")
        
        if target_user_name:
            return f"Ha bloccato l'utente «{target_user_name}」"
        return "ha bloccato un utente"
    
    def _describe_generic(self) -> str:
        # 对于未知的动作类型，生成通用描述
        return f"Ha eseguito{self.action_type}operazione"


class ZepGraphMemoryUpdater:
    """
    Aggiornatore della memoria del grafo Zep
    
    Monitora il file di log delle actions simulate e aggiorna in tempo reale le nuove attività degli agent nel grafo Zep.
    Raggruppa per piattaforma e invia a Zep in batch dopo aver accumulato BATCH_SIZE attività.
    
    Tutte le azioni significative vengono aggiornate su Zep; action_args conterrà le informazioni di contesto complete:
    - Testo originale del post a cui è stato messo like/dislike
    - Testo originale del post ripubblicato/citato
    - Nome utente seguito/bloccato
    - Testo originale del commento a cui è stato messo like/dislike
    """
    
    # 批量发送大小（每个平台累积多少条后发送）
    BATCH_SIZE = 5
    
    # 平台名称映射（用于控制台显示）
    PLATFORM_DISPLAY_NAMES = {
        'twitter': 'Mondo 1',
        'reddit': 'Mondo 2',
    }
    
    # 发送间隔（秒），避免请求过快
    SEND_INTERVAL = 0.5
    
    # 重试配置
    MAX_RETRIES = 3
    RETRY_DELAY = 2  # 秒
    
    def __init__(self, graph_id: str, api_key: Optional[str] = None):
        """
        Inizializza l'aggiornatore
        
        Args:
            graph_id: ID del grafo Zep
            api_key: API Key Zep (opzionale, per impostazione predefinita letta dalla configurazione)
        """
        self.graph_id = graph_id
        self.api_key = api_key or Config.ZEP_API_KEY
        
        if not self.api_key:
            raise ValueError("ZEP_API_KEY non configurata")
        
        self.client = Zep(api_key=self.api_key)
        
        # 活动队列
        self._activity_queue: Queue = Queue()
        
        # 按平台分组的活动缓冲区（每个平台各自累积到BATCH_SIZE后批量发送）
        self._platform_buffers: Dict[str, List[AgentActivity]] = {
            'twitter': [],
            'reddit': [],
        }
        self._buffer_lock = threading.Lock()
        
        # 控制标志
        self._running = False
        self._worker_thread: Optional[threading.Thread] = None
        
        # 统计
        self._total_activities = 0  # 实际添加到队列的活动数
        self._total_sent = 0        # 成功发送到Zep的批次数
        self._total_items_sent = 0  # 成功发送到Zep的活动条数
        self._failed_count = 0      # 发送失败的批次数
        self._skipped_count = 0     # 被过滤跳过的活动数（DO_NOTHING）
        
        logger.info(f"Inizializzazione di ZepGraphMemoryUpdater completata: graph_id={graph_id}, batch_size={self.BATCH_SIZE}")
    
    def _get_platform_display_name(self, platform: str) -> str:
        """Ottieni il nome visualizzato della piattaforma"""
        return self.PLATFORM_DISPLAY_NAMES.get(platform.lower(), platform)
    
    def start(self):
        """Avvia il thread di lavoro in background"""
        if self._running:
            return
        
        self._running = True
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            daemon=True,
            name=f"ZepMemoryUpdater-{self.graph_id[:8]}"
        )
        self._worker_thread.start()
        logger.info(f"ZepGraphMemoryUpdater avviato: graph_id={self.graph_id}")
    
    def stop(self):
        """Arresta il thread di lavoro in background"""
        self._running = False
        
        # 发送剩余的活动
        self._flush_remaining()
        
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=10)
        
        logger.info(f"ZepGraphMemoryUpdater arrestato: graph_id={self.graph_id}, "
                   f"total_activities={self._total_activities}, "
                   f"batches_sent={self._total_sent}, "
                   f"items_sent={self._total_items_sent}, "
                   f"failed={self._failed_count}, "
                   f"skipped={self._skipped_count}")
    
    def add_activity(self, activity: AgentActivity):
        """
        Aggiungi un'attività dell'agent alla coda
        
        Tutte le azioni significative vengono aggiunte alla coda, incluse:
        - CREATE_POST (pubblica post)
        - CREATE_COMMENT (commenta)
        - QUOTE_POST (cita post)
        - SEARCH_POSTS (cerca post)
        - SEARCH_USER (cerca utente)
        - LIKE_POST/DISLIKE_POST (like/dislike a un post)
        - REPOST (ripubblica)
        - FOLLOW (segui)
        - MUTE (blocca)
        - LIKE_COMMENT/DISLIKE_COMMENT (like/dislike a un commento)
        
        action_args conterrà le informazioni di contesto complete (come il testo originale del post, il nome utente, ecc.).
        
        Args:
            activity: Record dell'attività dell'Agent
        """
        # 跳过DO_NOTHING类型的活动
        if activity.action_type == "DO_NOTHING":
            self._skipped_count += 1
            return
        
        self._activity_queue.put(activity)
        self._total_activities += 1
        logger.debug(f"Aggiunta attività alla coda Zep: {activity.agent_name} - {activity.action_type}")
    
    def add_activity_from_dict(self, data: Dict[str, Any], platform: str):
        """
        Aggiungi attività da dati dizionario
        
        Args:
            data: Dati dizionario analizzati da actions.jsonl
            platform: Nome della piattaforma (twitter/reddit)
        """
        # 跳过事件类型的条目
        if "event_type" in data:
            return
        
        activity = AgentActivity(
            platform=platform,
            agent_id=data.get("agent_id", 0),
            agent_name=data.get("agent_name", ""),
            action_type=data.get("action_type", ""),
            action_args=data.get("action_args", {}),
            round_num=data.get("round", 0),
            timestamp=data.get("timestamp", datetime.now().isoformat()),
        )
        
        self.add_activity(activity)
    
    def _worker_loop(self):
        """Ciclo di lavoro in background - invia le attività a Zep in batch per piattaforma"""
        while self._running or not self._activity_queue.empty():
            try:
                # 尝试从队列获取活动（超时1秒）
                try:
                    activity = self._activity_queue.get(timeout=1)
                    
                    # 将活动添加到对应平台的缓冲区
                    platform = activity.platform.lower()
                    with self._buffer_lock:
                        if platform not in self._platform_buffers:
                            self._platform_buffers[platform] = []
                        self._platform_buffers[platform].append(activity)
                        
                        # 检查该平台是否达到批量大小
                        if len(self._platform_buffers[platform]) >= self.BATCH_SIZE:
                            batch = self._platform_buffers[platform][:self.BATCH_SIZE]
                            self._platform_buffers[platform] = self._platform_buffers[platform][self.BATCH_SIZE:]
                            # 释放锁后再发送
                            self._send_batch_activities(batch, platform)
                            # 发送间隔，避免请求过快
                            time.sleep(self.SEND_INTERVAL)
                    
                except Empty:
                    pass
                    
            except Exception as e:
                logger.error(f"Eccezione nel ciclo di lavoro: {e}")
                time.sleep(1)
    
    def _send_batch_activities(self, activities: List[AgentActivity], platform: str):
        """
        Invia le attività in batch al grafo Zep (unite in un unico testo)
        
        Args:
            activities: Elenco delle attività dell'Agent
            platform: Nome della piattaforma
        """
        if not activities:
            return
        
        # 将多条活动合并为一条文本，用换行分隔
        episode_texts = [activity.to_episode_text() for activity in activities]
        combined_text = "\n".join(episode_texts)
        
        # 带重试的发送
        for attempt in range(self.MAX_RETRIES):
            try:
                self.client.graph.add(
                    graph_id=self.graph_id,
                    type="text",
                    data=combined_text
                )
                
                self._total_sent += 1
                self._total_items_sent += len(activities)
                display_name = self._get_platform_display_name(platform)
                logger.info(f"Invio in batch riuscito di {len(activities)} elementi{display_name}attività al grafo {self.graph_id}")
                logger.debug(f"Anteprima contenuto batch: {combined_text[:200]}...")
                return
                
            except Exception as e:
                if attempt < self.MAX_RETRIES - 1:
                    logger.warning(f"Invio in batch a Zep fallito (tentativo {attempt + 1}/{self.MAX_RETRIES}): {e}")
                    time.sleep(self.RETRY_DELAY * (attempt + 1))
                else:
                    logger.error(f"Invio in batch a Zep fallito, nuovo tentativo eseguito{self.MAX_RETRIES}volte: {e}")
                    self._failed_count += 1
    
    def _flush_remaining(self):
        """Invia le attività rimanenti nella coda e nel buffer"""
        # 首先处理队列中剩余的活动，添加到缓冲区
        while not self._activity_queue.empty():
            try:
                activity = self._activity_queue.get_nowait()
                platform = activity.platform.lower()
                with self._buffer_lock:
                    if platform not in self._platform_buffers:
                        self._platform_buffers[platform] = []
                    self._platform_buffers[platform].append(activity)
            except Empty:
                break
        
        # 然后发送各平台缓冲区中剩余的活动（即使不足BATCH_SIZE条）
        with self._buffer_lock:
            for platform, buffer in self._platform_buffers.items():
                if buffer:
                    display_name = self._get_platform_display_name(platform)
                    logger.info(f"Invia{display_name}Attività rimanenti sulla piattaforma: {len(buffer)} elementi")
                    self._send_batch_activities(buffer, platform)
            # 清空所有缓冲区
            for platform in self._platform_buffers:
                self._platform_buffers[platform] = []
    
    def get_stats(self) -> Dict[str, Any]:
        """Ottieni le informazioni statistiche"""
        with self._buffer_lock:
            buffer_sizes = {p: len(b) for p, b in self._platform_buffers.items()}
        
        return {
            "graph_id": self.graph_id,
            "batch_size": self.BATCH_SIZE,
            "total_activities": self._total_activities,  # 添加到队列的活动总数
            "batches_sent": self._total_sent,            # 成功发送的批次数
            "items_sent": self._total_items_sent,        # 成功发送的活动条数
            "failed_count": self._failed_count,          # 发送失败的批次数
            "skipped_count": self._skipped_count,        # 被过滤跳过的活动数（DO_NOTHING）
            "queue_size": self._activity_queue.qsize(),
            "buffer_sizes": buffer_sizes,                # 各平台缓冲区大小
            "running": self._running,
        }


class ZepGraphMemoryManager:
    """
    Gestore di più aggiornatori della memoria del grafo Zep per le simulazioni
    
    Ogni simulazione può avere la propria istanza di aggiornatore
    """
    
    _updaters: Dict[str, ZepGraphMemoryUpdater] = {}
    _lock = threading.Lock()
    
    @classmethod
    def create_updater(cls, simulation_id: str, graph_id: str) -> ZepGraphMemoryUpdater:
        """
        Crea un aggiornatore della memoria del grafo per la simulazione
        
        Args:
            simulation_id: ID della simulazione
            graph_id: ID del grafo Zep
            
        Returns:
            Istanza di ZepGraphMemoryUpdater
        """
        with cls._lock:
            # 如果已存在，先停止旧的
            if simulation_id in cls._updaters:
                cls._updaters[simulation_id].stop()
            
            updater = ZepGraphMemoryUpdater(graph_id)
            updater.start()
            cls._updaters[simulation_id] = updater
            
            logger.info(f"Crea aggiornamento memoria grafo: simulation_id={simulation_id}, graph_id={graph_id}")
            return updater
    
    @classmethod
    def get_updater(cls, simulation_id: str) -> Optional[ZepGraphMemoryUpdater]:
        """Ottieni l'aggiornatore della simulazione"""
        return cls._updaters.get(simulation_id)
    
    @classmethod
    def stop_updater(cls, simulation_id: str):
        """Ferma e rimuovi l'aggiornatore della simulazione"""
        with cls._lock:
            if simulation_id in cls._updaters:
                cls._updaters[simulation_id].stop()
                del cls._updaters[simulation_id]
                logger.info(f"Aggiornamento memoria grafo arrestato: simulation_id={simulation_id}")
    
    # 防止 stop_all 重复调用的标志
    _stop_all_done = False
    
    @classmethod
    def stop_all(cls):
        """Ferma tutti gli aggiornatori"""
        # 防止重复调用
        if cls._stop_all_done:
            return
        cls._stop_all_done = True
        
        with cls._lock:
            if cls._updaters:
                for simulation_id, updater in list(cls._updaters.items()):
                    try:
                        updater.stop()
                    except Exception as e:
                        logger.error(f"Arresto dell'aggiornamento non riuscito: simulation_id={simulation_id}, error={e}")
                cls._updaters.clear()
            logger.info("Tutti gli aggiornatori della memoria del grafo sono stati fermati")
    
    @classmethod
    def get_all_stats(cls) -> Dict[str, Dict[str, Any]]:
        """Ottieni le statistiche di tutti gli aggiornatori"""
        return {
            sim_id: updater.get_stats() 
            for sim_id, updater in cls._updaters.items()
        }
