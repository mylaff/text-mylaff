from random import randint
from time import sleep
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, TypeVar, Generic
from enum import IntEnum

import vk_api

from store import Store
from cache import Cache

T = TypeVar('T')


class VkApiCount(IntEnum):
    '''Константы поля count для запроса.'''
    WALL_GET = 10  # Максимум 100
    WALL_GET_COMMENTS = 100  # Максимум 100


@dataclass
class VkCollectionReply(Generic[T]):
    count: int
    items: list[T]

    @classmethod
    def from_reply(
        cls, 
        reply: dict[str, Any], 
        factory: Callable[[Any, ...], T]
    ) -> 'VkCollectionReply[T]':
        return cls(reply['count'], list(map(lambda x: factory(**x), reply['items'])))
    
    @classmethod
    def empty(cls) -> 'VkCollectionReply[T]':
        return cls(0, list())


@dataclass(init=False)
class VkPostComments:
    '''
    Урезанный dataclass поля comments ответа API VK. Оставлены только нужные поля.
    Полное описание сущности: https://dev.vk.com/ru/reference/objects/post
    '''
    count: int
    can_open: bool

    def __init__(self, count: int, can_open: bool = True, **kwargs):
        self.count = count
        self.can_open = can_open


@dataclass(init=False)
class VkPost:
    '''
    Урезанный dataclass ответа API VK. Оставлены только нужные поля.
    Полное описание сущности: https://dev.vk.com/ru/reference/objects/post
    '''
    id: int
    owner_id: int
    text: str
    comments: VkPostComments

    def __init__(
            self, 
            id: int,
            owner_id: int,
            text: str,
            comments: dict,
            **kwargs
    ) -> None:
        self.id = id
        self.owner_id = owner_id
        self.text = text
        self.comments = VkPostComments(**comments)


@dataclass(init=False)
class VkComment:
    '''
    Урезанный dataclass ответа API VK. Оставлены только нужные поля.
    Полное описание сущности: https://dev.vk.com/ru/reference/objects/comment
    '''
    id: int
    text: str

    def __init__(self, id: int, text: str, **kwargs):
        self.id = id
        self.text = text


class Crawler(ABC):
    @abstractmethod
    def crawl(self, count: int, **kwargs) -> int:
        raise NotImplementedError()


class Throttle:
    def __init__(self, min_sleep_ms: int = 4000, max_sleep_max: int = 10000):
        self._min_sleep_ms = min_sleep_ms
        self._max_sleep_max = max_sleep_max
    
    def sleep(self) -> None:
        tts = randint(self._min_sleep_ms, self._max_sleep_max)
        print(f'Sleeping for {tts / 1000}s.')
        sleep(tts / 1000)


class VkApiFactory:
    @staticmethod
    def user(login: str, password: str) -> vk_api.VkApi:
        client = vk_api.VkApi(
            login=login, password=password,
            captcha_handler=VkApiFactory._captcha_handler
        )
        client.auth()

        return client
    
    @staticmethod
    def user_token(token: str) -> vk_api.VkApi:
        client = vk_api.VkApi(token=token)
        return client

    @staticmethod
    def _captcha_handler(captcha):
        key = input(f"Enter captcha code {captcha.get_url()}: ").strip()

        return captcha.try_again(key)


class VkCrawler(Crawler):
    def __init__(self, client: vk_api.VkApi, store: Store):
        self._store = store
        self._client = client
        self._throttle = Throttle()
        self._posts_cache = Cache('posts_cache.json')
        self._comments_cache = Cache('comments_cache.json')

    def crawl(self, count, **kwargs) -> int:
        processed, collected = 0, 0
        posts_queue: list[VkPost] = []
        group_id = self._validate_owner_id(kwargs['owner_id'])

        print(f'Crawling posts of the group with id {group_id}')

        while collected < count:
            posts_queue.extend(self._get_posts_on_wall(group_id).items)

            if len(posts_queue) == 0:
                raise ValueError('Queue was not extended: API returned empty items for wall')

            while posts_queue and collected < count:
                post = posts_queue.pop()
                processed += 1
                collected += self._process_post(post)
                self._throttle.sleep()
                print(f'Collected: {collected} / {count} (processed posts: {processed})')
        
        return collected


    def _process_post(self, post: VkPost) -> int:
        def comment_to_entry(comment: VkComment):
            text = comment.text.replace('\n', '\\n')
            # Краулер сохраняет все комментарии как нетоксичные, uwu :3
            return {'text': text, 'is_toxic': False}

        def comment_filter(comment: VkComment) -> bool:
            # Некоторые сообщения содержат только вложения
            return comment.text != ""

        if not self._should_process_post(post):
            print(f'Post with id: {post.id} should not be processed')
            return 0

        print(f'Processing post with id: {post.id} (owner: {post.owner_id})')

        comments = self._get_comments_for_post(post)
        comments = filter(comment_filter, comments.items)
        data = list(map(comment_to_entry, comments))

        if len(data) != 0:
            self._store.save_all(data)
            print(f'Saved {len(data)} rows into store')
        else:
            print(f'Got empty comment list for post id: {post.id}')

        return len(data)

    def _get_posts_on_wall(self, owner_id: int, limit: int = 500) -> VkCollectionReply[VkPost]:
        response = self._posts_cache.get_or_compute(
            owner_id,
            lambda: self._perform_request(
                'wall.get', VkApiCount.WALL_GET, {'owner_id': owner_id}, limit=limit
            )
        )
        collection = VkCollectionReply.from_reply(response, VkPost)

        self._debug_print_id_ranges_of_entities("posts", collection)
        
        return collection

    def _get_comments_for_post(
        self, 
        post: VkPost,
        limit: int = 500
    ) -> VkCollectionReply[VkComment]:
        if not post.comments.can_open:
            print(f'Current API user can not access comments on post: {post.id}')
            return VkCollectionReply.empty()

        if post.comments.count == 0:
            print(f'Given post with id: {post.id} reportedly has 0 posts. Returning empty stub.')
            return VkCollectionReply.empty()

        values = {
            'owner_id': post.owner_id, 
            'post_id': post.id, 
            'need_likes': 0, 
            'preview_length': 0,
            'sort': 'desc'
        }

        response = self._comments_cache.get_or_compute(
            (post.owner_id, post.id),
            lambda: self._perform_request(
                'wall.getComments', VkApiCount.WALL_GET_COMMENTS, values, limit=limit
            )
        )
        collection = VkCollectionReply.from_reply(response, VkComment) 

        return collection

    def _get_vk_tools(self) -> vk_api.VkTools:
        return vk_api.VkTools(self._client)

    def _perform_request(
        self,
        method: str,
        max_count: int,
        values: dict[str, Any],
        **kwargs
    ) -> VkCollectionReply[T]:
        print(f'Requesting method: {method} (max_count: {max_count})')
        tools = self._get_vk_tools()
        response = tools.get_all(method, max_count, values, **kwargs)
        print(f'Got {response["count"]} items for method: {method}')

        return response
    
    @staticmethod
    def _should_process_post(post: VkPost) -> bool:
        return post.comments.can_open and post.comments.count > 0

    @staticmethod
    def _debug_print_id_ranges_of_entities(name: str, collection: VkCollectionReply) -> None:
        if collection.count == 0:
            print(f'Empty collection "{name}", duh')
        elif collection.count == 1:
            print(f'Collection "{name}" contains only id {collection.items[0].id}')
        else:
            print(f'Collection "{name}" starts with id {collection.items[0].id} and ' +
                  f'ends with id {collection.items[-1].id}')

    @staticmethod
    def _validate_owner_id(owner_id: int) -> int:
        print(f'Validating owner_id: {owner_id}')

        if owner_id < 0:
            print(f'Everything is okay with owner_id: {owner_id}. Type: group.')
        else:
            raise ValueError(f'owner_id {owner_id} is not group id type. ' +
                             'Group id must be a negative number.')
        return owner_id
