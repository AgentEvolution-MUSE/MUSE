"""
AppWorld environment profile for supervision generation.
=================================================

Inject environment descriptions during Supervision Generation exploration and summarization.
"""

from typing import Optional

from muse.supervision_generator.env_profile import (
    EnvProfile,
    EnvEntity,
    EnvEntityOperation,
    TaskPreference,
)


def _op(name: str, desc: str) -> EnvEntityOperation:
    return EnvEntityOperation(name=name, description=desc)


# =============================================================================
#  AppWorld（Venmo, Amazon, Spotify, Gmail, Simple Note, Phone, Todoist, Splitwise, File System）
# =============================================================================

def get_appworld_profile() -> EnvProfile:
    """Preset description for the AppWorld environment."""
    entities = [
        EnvEntity(
            name="Venmo",
            description="A mobile payment service to send, request, and manage money transactions.",
            attrs={
                "Account": "User's Venmo account details.",
                "Friends": "List of Venmo friends.",
                "Transactions": "History of sent and received payments.",
            },
            operations=[
                _op("accept_request", "Accept pending payment requests."),
                _op("reject_request", "Reject payment requests."),
                _op("send_money", "Send money to a user."),
                _op("request_money", "Request money from a user."),
                _op("like_transaction", "Like a Venmo transaction."),
                _op("remind_request", "Send reminders for pending requests."),
                _op("manage_friends", "Befriend or unfriend users on Venmo."),
                _op("change_password", "Change account password."),
            ],
        ),
        EnvEntity(
            name="Amazon",
            description="An online e-commerce platform for purchasing, returning, and reviewing products.",
            attrs={
                "Account": "User's Amazon account details.",
                "Cart": "Items currently in the shopping cart.",
                "Wishlist": "Products saved for later purchase.",
                "Orders": "Purchase history and delivery details.",
            },
            operations=[
                _op("place_order", "Place an order for products."),
                _op("return_item", "Initiate a return process."),
                _op("manage_cart", "Add, remove, or move items in the cart."),
                _op("manage_wishlist", "Add or remove items from wishlist."),
                _op("post_question", "Post a product-related question."),
                _op("write_review", "Write or update a product review."),
                _op("check_delivery", "Check delivery date for an order."),
            ],
        ),
        EnvEntity(
            name="Spotify",
            description="A music streaming service with song, album, and playlist management.",
            attrs={
                "Song Library": "Songs saved by the user.",
                "Album Library": "Albums saved by the user.",
                "Playlists": "User-created or followed playlists.",
            },
            operations=[
                _op("play_song", "Play a song, album, or playlist."),
                _op("like_song", "Like songs or albums."),
                _op("unfollow_artist", "Unfollow an artist."),
                _op("follow_artist", "Follow an artist."),
                _op("create_playlist", "Create a new playlist."),
                _op("remove_song", "Remove songs from library or playlist."),
                _op("export_library", "Export song/album/playlist data."),
            ],
        ),
        EnvEntity(
            name="Gmail",
            description="An email service for sending, receiving, labeling, and managing emails.",
            attrs={
                "Inbox": "List of received email threads.",
                "Outbox": "List of sent email threads.",
                "Labels": "Custom labels to organize emails.",
            },
            operations=[
                _op("send_email", "Send an email."),
                _op("forward_email", "Forward an email."),
                _op("reply_email", "Reply to an email."),
                _op("delete_email", "Delete emails."),
                _op("label_email", "Label emails."),
                _op("star_email", "Star or unstar email threads."),
            ],
        ),
        EnvEntity(
            name="Simple Note",
            description="A note-taking app for storing and managing notes and lists.",
            attrs={"Notes": "Collection of user notes.", "Tags": "Tags for organizing notes."},
            operations=[
                _op("export_note", "Export notes."),
                _op("update_note", "Update or edit a note."),
                _op("add_note", "Add a new note."),
                _op("note_to_playlist", "Create a playlist from note content."),
            ],
        ),
        EnvEntity(
            name="Phone",
            description="A mobile device for calls, text messages, voice messages, and alarms.",
            attrs={
                "Contacts": "List of saved contacts.",
                "Messages": "Text and voice messages.",
                "Alarms": "Configured alarms on the device.",
            },
            operations=[
                _op("send_text", "Send a text message."),
                _op("send_voice", "Send a voice message."),
                _op("set_alarm", "Set or update an alarm."),
            ],
        ),
        EnvEntity(
            name="Todoist",
            description="A task management and to-do list application.",
            attrs={"Projects": "User's task projects.", "Tasks": "Individual tasks in projects."},
            operations=[
                _op("complete_task", "Complete tasks."),
                _op("update_task", "Update tasks."),
                _op("move_task", "Move tasks between projects."),
            ],
        ),
        EnvEntity(
            name="Splitwise",
            description="An app for tracking shared expenses and balances.",
            attrs={"Groups": "Expense sharing groups.", "Expenses": "List of shared expenses."},
            operations=[
                _op("add_expense", "Add a shared expense."),
                _op("settle_expense", "Settle or record payments."),
            ],
        ),
        EnvEntity(
            name="File System",
            description="A local file storage system for managing files and directories.",
            attrs={
                "Directories": "Folder structure for files.",
                "Files": "Stored documents, images, and other file types.",
            },
            operations=[
                _op("download_file", "Download a file."),
                _op("move_file", "Move files."),
                _op("compress_file", "Compress files."),
                _op("delete_file", "Delete files."),
                _op("reorganize_files", "Change file organization structure."),
            ],
        ),
    ]
    profile = EnvProfile(
        name="Bob",
        background="A general computer user.",
        task_preference=TaskPreference(num_entities=2, num_operations=3, difficulty=3),
    )
    profile.add_entities(entities)
    return profile


# =============================================================================
# =============================================================================



# =============================================================================
# =============================================================================



# =============================================================================
# Retrieve the preset profile by env_type
# =============================================================================

def get_prelude_profile(env_type: str) -> Optional[EnvProfile]:
    """Return the AppWorld profile supplied with the paper implementation."""
    if (env_type or '').strip().lower() == 'appworld':
        return get_appworld_profile()
    return None
