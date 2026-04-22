__all__ = ['setup_logger']


class Logger(object):
    def __init__(self, log_file, command):
        self.log_file = log_file
        if command:
            #  self._print(command)
            self._write(command)

    def output(self, epoch, enc_losses, dec_losses, training_samples, testing_samples,
               enc_mAP, dec_mAP, running_time, debug=True, log=''):
        log += 'Epoch: {:2} | train enc_loss: {:.5f} dec_loss: {:.5f} | '.format(
            epoch,
            enc_losses['train'] / training_samples,
            dec_losses['train'] / training_samples,
        )
        log += 'test enc_loss: {:.5f} dec_loss: {:.5f} enc_mAP: {:.5f} dec_mAP: {:.5f} | '.format(
            enc_losses['test'] / testing_samples,
            dec_losses['test'] / testing_samples,
            enc_mAP,
            dec_mAP,
        ) if debug else ''
        log += 'running time: {:.2f} sec'.format(
            running_time,
        )

        self._print(log)
        self._write(log)

    def _print(self, log):
        print(log)

    def _write(self, log):
        with open(self.log_file, 'a+') as f:
            f.write(log + '\n')

    def output_print(self, log):
        self._print(log)
        self._write(log)
    
    def log_epoch(self, epoch, loss, tr_loss, count_inf, train_acc, val_acc,test_acc=None, lr=None):
        msg = (
            f"epoch={epoch} "
            f"loss={loss:.6f} "
            f"tr_loss={tr_loss:.6f} "
            f"count_infinite_tr={count_inf} "
            f"train_acc={train_acc:.6f} "
            f"val_acc={val_acc:.6f}"
        )

        if test_acc is not None:
            msg += f" test_acc={test_acc:.6f}"

        if lr is not None:
            msg += f" lr={lr:.6e}"

        self._print(msg)
        self._write(msg)


def setup_logger(log_file, command=''):
    return Logger(log_file, command)