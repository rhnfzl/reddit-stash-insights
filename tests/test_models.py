"""Tests for core data models."""
import unittest


class TestPost(unittest.TestCase):
    def test_post_optional_fields_default_to_none(self):
        from rsi.core.models import Post

        post = Post(
            id="abc",
            subreddit="test",
            title="Test",
            body="",
            permalink="https://reddit.com/...",
            file_path="test/POST_abc.md",
        )
        self.assertIsNone(post.author)
        self.assertIsNone(post.timestamp)
        self.assertIsNone(post.flair)
        self.assertEqual(post.score, 0)
        self.assertEqual(post.comment_count, 0)

    def test_post_search_text_combines_title_and_body(self):
        from rsi.core.models import Post

        post = Post(
            id="x", subreddit="s", title="My Title",
            body="The body content here",
            permalink="https://...", file_path="s/POST_x.md",
        )
        text = post.search_text()
        self.assertIn("My Title", text)
        self.assertIn("The body content here", text)


class TestComment(unittest.TestCase):
    def test_comment_search_text(self):
        from rsi.core.models import Comment

        comment = Comment(
            id="x", subreddit="s", author="u",
            body="This is the comment body",
            permalink="https://...", file_path="s/COMMENT_x.md",
            parent_title="Parent Post Title",
        )
        text = comment.search_text()
        self.assertIn("Parent Post Title", text)
        self.assertIn("This is the comment body", text)


if __name__ == "__main__":
    unittest.main()
