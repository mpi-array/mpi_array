"""
=====================================
The :mod:`mpi_array.logging` Module
=====================================

Default initialisation of python logging.


Some simple wrappers of python built-in :mod:`logging` module
for :mod:`mpi_array` logging.

.. currentmodule:: mpi_array.logging

Classes and Functions
=====================

.. autosummary::
   :toctree: generated/

   SplitStreamHandler - A :obj:`logging.StreamHandler` which splits errors and warnings to *stderr*.
   MessageFormatFilter - A :obj:`logging.Filter` which formats the message of records.
   initialise_loggers - Initialises handlers and formatters for loggers.
   get_rank_logger - Returns :obj:`logging.Logger` for MPI ranks.
   get_root_logger - Returns :obj:`logging.Logger` for MPI root-rank.
   LoggerFactory - Factory class for generating :obj:`logging.Logger` objects.
   MultiLineFormatter - A :obj:`logging.Formatter` which prefixes each line of a message.
   get_handlers - The handlers of a logger.
   get_handler_classes - The classes of the handlers of a logger.

Attributes
==========

.. autodata:: logger_factory

"""

from __future__ import absolute_import

import mpi4py.MPI as _mpi
import sys
import logging as _builtin_logging
from logging import *  # noqa: F401,F403
import copy as _copy


class SplitStreamHandler(_builtin_logging.Handler):

    """
    A python :obj:`logging.handlers` :samp:`Handler` class for
    splitting logging messages to different streams depending on
    the logging-level.
    """

    terminator = '\n'

    def __init__(self, outstr=sys.stdout, errstr=sys.stderr, splitlevel=_builtin_logging.WARNING):
        """
        Initialise with a pair of streams and a threshold level which determines
        the stream where the messages are written.

        :type outstr: file-like
        :param outstr: Logging messages are written to this stream if
           the message level is less than :samp:`self.splitLevel`.
        :type errstr: file-like
        :param errstr: Logging messages are written to this stream if
           the message level is greater-than-or-equal-to :samp:`self.splitLevel`.
        :type splitlevel: int
        :param splitlevel: Logging level threshold determining split streams for log messages.
        """
        self.outStream = outstr
        self.errStream = errstr
        self.splitLevel = splitlevel
        _builtin_logging.Handler.__init__(self)

    def flush(self):
        """
        Flushes the stream.
        """
        self.acquire()
        try:
            if self.outStream and hasattr(self.outStream, "flush"):
                self.outStream.flush()
            if self.errStream and hasattr(self.errStream, "flush"):
                self.errStream.flush()
        finally:
            self.release()

    def emit(self, record):
        """
        Emit a record.

        If a formatter is specified, it is used to format the record.
        The record is then written to the stream with a trailing newline.  If
        exception information is present, it is formatted using
        traceback.print_exception and appended to the stream.  If the stream
        has an 'encoding' attribute, it is used to determine how to do the
        output to the stream.
        """
        try:
            msg = self.format(record)
            if record.levelno < self.splitLevel:
                stream = self.outStream
            else:
                stream = self.errStream
            stream.write(msg)
            stream.write(self.terminator)
            self.flush()
        except (KeyboardInterrupt, SystemExit):  # pragma: no cover
            raise
        except BaseException:
            self.handleError(record)


def get_handlers(logger):
    """
    Returns the handler objects for the specified :obj:`logging.Logger`
    object. Searches up the parent tree to find handlers (the parents
    to which the logger propagates messages).

    :type logger: :obj:`logging.Logger`
    :param logger: Searches this :obj:`logging.Logger` and parents
       to find :obj:`logging.Handler` objects.

    :rtype: :obj:`list`
    :return: :obj:`list` of :obj:`logging.Handler` instance objects.
    """
    handler_list = list(logger.handlers)
    if logger.propagate and (logger.parent is not None):
        handler_list += get_handlers(logger.parent)
    return handler_list


def get_handler_classes(logger):
    """
    Returns the handler classes of handler objects associated with the
    specified :obj:`logging.Logger` object. Searches up the parent tree
    to find handlers.

    :type logger: :obj:`logging.Logger`
    :param logger: Searches this :obj:`logging.Logger` and parents
       to find :obj:`logging.Handler` objects.

    :rtype: :obj:`list`
    :return: :obj:`list` of :obj:`logging.Handler` class objects.
    """
    return list(set([h.__class__ for h in get_handlers(logger)]))


class MultiLineFormatter(_builtin_logging.Formatter):

    """
    Over-rides :obj:`logging.Formatter.format` to format all lines
    of a mulit-line log message.
    """

    #: Defines multiple lines.
    multi_line_split_string = "\n"

    def format(self, record):
        """
        Converts record to formatted string, each line of a multi-line
        message string is individually formatted. This includes the lines
        of the exception traceback and stack information, which are added
        once (to the message).
        """
        # take care of the substitutions in record.args first
        fs = _builtin_logging.Formatter.format(self, record)
        messages = fs.split(self.multi_line_split_string)
        s_list = [messages[0], ]
        # Now format each line individually (no substitutions, the traceback
        # and stack information are lines of the message already).
        for msg in messages[1:]:
            single_line_record = _copy.copy(record)
            single_line_record.args = None
            single_line_record.msg = msg
            single_line_record.exc_info = None
            single_line_record.exc_text = None
            single_line_record.stack_info = None
            fs = _builtin_logging.Formatter.format(self, single_line_record)
            s_list.append(fs)

        return self.multi_line_split_string.join(s_list)


class MessageFormatFilter(_builtin_logging.Filter):

    """
    A :obj:`logging.Filter` which replaces the message of a record with the formatted
    record. A :obj:`logging.Formatter` formats it, with the exception traceback and the
    stack information. Added to a logger, the filter makes the handlers of the logger and
    of its ancestors output the formatted message.
    """

    def __init__(self, formatter):
        """
        Initialise.

        :type formatter: :obj:`logging.Formatter`
        :param formatter: Formats the records.
        """
        _builtin_logging.Filter.__init__(self)
        self.formatter = formatter

    def filter(self, record):
        """
        Replaces the message of :samp:`{record}` with the formatted record. If formatting
        raises, for example for arguments which don't match the message, it
        leaves :samp:`{record}` unchanged. The handlers then report the error
        (:meth:`logging.Handler.handleError`), and the logging call doesn't raise.

        :type record: :obj:`logging.LogRecord`
        :param record: The record to format.
        :rtype: :obj:`bool`
        :return: :samp:`True`, the record is logged.
        """
        try:
            msg = self.formatter.format(record)
        except Exception:
            return True
        record.msg = msg
        record.args = None
        record.exc_info = None
        record.exc_text = None
        record.stack_info = None
        return True


class LoggerFactory (object):

    """
    Factory for generating :obj:`logging.Logger` instances.
    """

    def __init__(self):
        """
        """
        pass

    def get_formatter(self, prefix_string="MPIARY|"):
        """
        Returns :obj:`logging.Formatter` object which produces messages
        with *time* and :samp:`prefix_string` prefix.

        :type prefix_string: :obj:`str` or :samp:`None`
        :param prefix_string: Prefix for all logging messages.
        :rtype: :obj:`logging.Formatter`
        :return: Regular formatter for logging.
        """
        if (prefix_string is None):
            prefix_string = ""
        formatter = \
            MultiLineFormatter(
                "%(asctime)s|" + prefix_string + "%(message)s",
                "%H:%M:%S"
            )

        return formatter

    def get_rank_logger(self, name, comm=None, ranks=None, rank_string="rank"):
        """
        Returns a :obj:`logging.Logger` object with time-stamp, :samp:`{comm}.Get_name()`
        and :samp:`{comm}.Get_rank()` in the message. The handlers of the :samp:`{name}`
        logger and of its ancestors output the messages. Each line of a message starts
        with this prefix (see :meth:`get_formatter`). Configure the handlers with, for
        example, :func:`initialise_loggers`.

        :type name: :obj:`str`
        :param name: Name of logger (note that the name of logger actually created
           is :samp:`{name} + "." + {comm}.Get_name() + "." + {rank_string} + "." + {rank}`,
           where :samp:`{rank}` is :samp:`{comm}.Get_rank()` zero-padded to the number of digits
           of the largest rank of :obj:`mpi4py.MPI.COMM_WORLD`).
        :type comm: :obj:`mpi4py.MPI.Comm`
        :param comm: MPI communicator. Used for determining the rank of this process.
            If :samp:`None` uses :samp:`mpi4py.MPI.COMM_WORLD`.
        :type ranks: :obj:`None` or :obj:`list`-of-:obj:`int`
        :param ranks: Limits logging output to ranks specified in this list.
            If :samp:`None`, all ranks produce logging output.
        :type rank_string: :obj:`str`
        :param rank_string: Precedes the rank in the logger name and in the message
            prefix (:samp:`"root"` for :meth:`get_root_logger`).
        :rtype: :obj:`logging.Logger`
        :return: Logger object.
        """
        if comm is None:
            comm = _mpi.COMM_WORLD

        rank_logger = \
            _builtin_logging.getLogger(
                str(
                    name +
                    "." +
                    comm.Get_name() +
                    "." +
                    rank_string +
                    "." +
                    (("%%0%dd" % (len(str(_mpi.COMM_WORLD.size - 1)),)) % comm.Get_rank())
                )
            )
        rank_logger.handlers = []
        for message_format_filter in list(rank_logger.filters):
            if isinstance(message_format_filter, MessageFormatFilter):
                rank_logger.removeFilter(message_format_filter)
        f = \
            self.get_formatter(
                prefix_string=(
                    ("%%s|%%s%%0%dd|" % (len(str(_mpi.COMM_WORLD.size - 1)),))
                    %
                    (comm.Get_name(), rank_string, comm.Get_rank())
                )
            )
        if (ranks is None) or (comm.Get_rank() in ranks):
            # The messages are formatted with the rank prefix and then
            # propagate to the handlers of the ancestor loggers.
            rank_logger.propagate = True
            rank_logger.addFilter(MessageFormatFilter(f))
        else:
            # NullHandler is always silent
            rank_logger.propagate = False
            rank_logger.addHandler(_builtin_logging.NullHandler())

        return rank_logger

    def get_root_logger(self, name, comm=None, root_rank=0):
        """
        Returns a :obj:`logging.Logger` object with time-stamp, :samp:`{comm}.Get_name()`
        and :samp:`{comm}.Get_rank()` in the message. Logging output limited to
        the MPI rank specified by :samp:`{root_rank}`.

        :type name: :obj:`str`
        :param name: Name of logger (note that the name of logger actually
           created is :samp:`{name} + "." + {comm}.Get_name() + ".root." + {rank}`,
           where :samp:`{rank}` is :samp:`{comm}.Get_rank()` zero-padded to the number of digits
           of the largest rank of :obj:`mpi4py.MPI.COMM_WORLD`).
        :type comm: :obj:`mpi4py.MPI.Comm`
        :param comm: MPI communicator. Used for determining the rank of this process.
            If :samp:`None` uses :samp:`mpi4py.MPI.COMM_WORLD`.
        :type root_rank: :obj:`int`
        :param root_rank: Logging output is limited to this rank,
            the returned :obj:`logging.Logger` objects on
            other ranks have a :obj:`logging.NullHandler`.
        :rtype: :obj:`logging.Logger`
        :return: Logger object.
        """
        return self.get_rank_logger(name, comm, ranks=[root_rank, ], rank_string="root")


#: Factory for creating :obj:`logging.Logger` objects.
#: Can set value to different instance in order to
#: customise logging output.
logger_factory = LoggerFactory()


def get_rank_logger(name, comm=None, ranks=None):
    """
    Returns :obj:`logging.Logger` object for message logging.

    :type name: :obj:`str`
    :param name: Name of logger (note that the name of logger actually
       created is :samp:`{name} + "." + {comm}.Get_name() + ".rank." + {rank}`,
       where :samp:`{rank}` is :samp:`{comm}.Get_rank()` zero-padded to the number of digits
       of the largest rank of :obj:`mpi4py.MPI.COMM_WORLD`).
    :type comm: :obj:`mpi4py.MPI.Comm`
    :param comm: MPI communicator. Used for determining the rank of this process.
        If :samp:`None` uses :samp:`mpi4py.MPI.COMM_WORLD`.
    :type ranks: :obj:`None` or :obj:`list`-of-:obj:`int`
    :param ranks: Limits logging output to ranks specified in this list.
        If :samp:`None`, all ranks produce logging output.
    :rtype: :obj:`logging.Logger`
    :return: Logger object.
    """
    return logger_factory.get_rank_logger(name=name, comm=comm, ranks=ranks)


def get_root_logger(name, comm=None, root_rank=0):
    """
    Returns a :obj:`logging.Logger` object with time-stamp, :samp:`{comm}.Get_name()`
    and :samp:`{comm}.Get_rank()` in the message. Logging output limited to
    the MPI rank specified by :samp:`{root_rank}`.

    :type name: :obj:`str`
    :param name: Name of logger (note that the name of logger actually
       created is :samp:`{name} + "." + {comm}.Get_name() + ".root." + {rank}`,
       where :samp:`{rank}` is :samp:`{comm}.Get_rank()` zero-padded to the number of digits
       of the largest rank of :obj:`mpi4py.MPI.COMM_WORLD`).
    :type comm: :obj:`mpi4py.MPI.Comm`
    :param comm: MPI communicator. Used for determining the rank of this process.
        If :samp:`None` uses :samp:`mpi4py.MPI.COMM_WORLD`.
    :type root_rank: :obj:`int`
    :param root_rank: Logging output is limited to this rank,
        the returned :obj:`logging.Logger` objects on
        other ranks have a :obj:`logging.NullHandler`.
    :rtype: :obj:`logging.Logger`
    :return: Logger object.
    """
    return logger_factory.get_root_logger(name=name, comm=comm, root_rank=root_rank)


def initialise_loggers(names, log_level=_builtin_logging.WARNING, handler_class=SplitStreamHandler):
    """
    Initialises specified loggers to generate output at the
    specified logging level. If the specified named loggers do not exist,
    they are created. A logger gets a :samp:`{handler_class}` handler only if neither it
    nor the ancestors it propagates to have one. Otherwise, messages would be output
    more than once.

    :type names: :obj:`list` of :obj:`str`
    :param names: List of logger names.
    :type log_level: :obj:`int`
    :param log_level: Log level for messages, typically
       one of :obj:`logging.DEBUG`, :obj:`logging.INFO`, :obj:`logging.WARNING`,
       :obj:`logging.ERROR` or :obj:`logging.CRITICAL`.
       See :ref:`levels`.
    :type handler_class: One of the :obj:`logging.handlers` classes.
    :param handler_class: The handler class for output of log messages,
       for example :obj:`SplitStreamHandler` or :obj:`logging.StreamHandler`.

    """
    for name in names:
        logr = _builtin_logging.getLogger(name)
        if handler_class not in get_handler_classes(logr):
            logr.addHandler(handler_class())
        logr.setLevel(log_level)


__all__ = [s for s in dir() if not s.startswith('_')]
