import os
import json
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class Dataset_VTOL(Dataset):
    """Segment-aware loader for VTOL flight telemetry.

    Reads vtol_all.csv plus segments.json. Guarantees that no sample window
    ever crosses a flight boundary or a logging gap: window start indices are
    enumerated per segment, so every (seq_len + pred_len) block is contiguous
    in real time.

    Splits:
      train : first 85% of rows of each train segment (f02, f04)
      val   : last 15% of rows of each train segment
      test  : all test segments (f05a, f05b) in full
    The scaler is fit on train rows only.
    """

    def __init__(self, root_path, flag='train', size=None,
                 features='M', data_path='vtol_all.csv',
                 target='z', scale=True, timeenc=0, freq='h',
                 train_only=False, segments_file='segments.json',
                 val_frac=0.15):
        if size is None:
            self.seq_len, self.label_len, self.pred_len = 336, 48, 96
        else:
            self.seq_len, self.label_len, self.pred_len = size[0], size[1], size[2]

        assert flag in ['train', 'val', 'test']
        self.flag = flag
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path
        self.segments_file = segments_file
        self.val_frac = val_frac
        self.__read_data__()

    def __read_data__(self):
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))
        with open(os.path.join(self.root_path, self.segments_file)) as f:
            meta = json.load(f)

        # column order: date, other features, target last (matches Dataset_Custom)
        cols = [c for c in df_raw.columns if c not in ('date', self.target)]
        df_raw = df_raw[['date'] + cols + [self.target]]

        if self.features in ('M', 'MS'):
            df_data = df_raw[df_raw.columns[1:]]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]
        else:
            raise ValueError(f'unknown features mode: {self.features}')

        # ---- build sub-segment row ranges for each split -------------------
        train_ranges, val_ranges, test_ranges = [], [], []
        for m in meta:
            s, e, n = m['start'], m['end'], m['rows']
            if m['split'] == 'train':
                cut = s + int(round(n * (1.0 - self.val_frac)))
                train_ranges.append((s, cut))
                val_ranges.append((cut, e))
            else:
                test_ranges.append((s, e))

        # ---- scale using train rows only ----------------------------------
        self.scaler = StandardScaler()
        if self.scale:
            train_rows = np.concatenate(
                [df_data.values[a:b] for a, b in train_ranges], axis=0)
            self.scaler.fit(train_rows)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        # ---- synthetic time features --------------------------------------
        # Timestamps are synthesised (10 Hz), so calendar features carry no
        # information. DLinear/NLinear/PatchTST ignore x_mark; we pass zeros.
        data_stamp = np.zeros((len(df_raw), 4), dtype=np.float32)

        self.data_x = data
        self.data_y = data
        self.data_stamp = data_stamp

        ranges = {'train': train_ranges, 'val': val_ranges,
                  'test': test_ranges}[self.flag]

        # ---- enumerate valid window starts, never crossing a boundary -----
        need = self.seq_len + self.pred_len
        self.starts = []
        for a, b in ranges:
            last = b - need
            if last < a:
                continue
            self.starts.extend(range(a, last + 1))

        if len(self.starts) == 0:
            raise ValueError(
                f'no valid windows for flag={self.flag} with seq_len='
                f'{self.seq_len} pred_len={self.pred_len}. Segment lengths '
                f'are {[b - a for a, b in ranges]}; need {need} rows.')

        print(f'{self.flag} windows: {len(self.starts)} '
              f'(from {len(ranges)} segment(s), need {need} rows each)')

    def __getitem__(self, index):
        s_begin = self.starts[index]
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.starts)

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
