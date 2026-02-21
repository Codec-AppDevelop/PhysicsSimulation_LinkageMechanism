# -*- coding: utf-8 -*-
import os
import sys
import glob
import shutil
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import fsolve


def three_bar_link(X1, L1, X2, L2, X_0):

    def eqn_three_bar(X_t, X1_t, L1, X2_t, L2):

        [x1_t, y1_t] = X1_t
        [x2_t, y2_t] = X2_t

        [x, y] = X_t

        f1 = (x-x1_t)**2 + (y-y1_t)**2 - L1**2
        f2 = (x-x2_t)**2 + (y-y2_t)**2 - L2**2

        return [f1, f2]

    X1 = np.array(X1)
    X_res = np.zeros_like(X1)

    X_o = X_0
    for idx in range(X1.shape[0]):

        X_res[idx, :] = fsolve(eqn_three_bar, X_o, args=(X1[idx, :], L1, X2[idx, :], L2))
        X_o = X_res[idx, :]

    return X_res



def findIndex_matrix(matrix, key=True):
    matrixNp = np.array(matrix)

    idxList = []
    for i in range(matrixNp.shape[0]):
        for j in range(matrixNp.shape[1]):
            if i == j:
                continue

            if matrixNp[i, j] == key:
                idxList.append([i, j])

    return idxList


def calc_link_behavior(t, verticesMatrix, linkMatrix):

    vertNum = len(verticesMatrix)
    linkMatrixTmp = linkMatrix + linkMatrix.T

    verticesMatrix["order"] = 2
    for vertIdx in range(vertNum):
        if not (linkMatrix.at[vertIdx, vertIdx] == 0):
            verticesMatrix.at[vertIdx, "order"] = 0
        else:
            for vertIdx2 in range(vertNum):
                if vertIdx == vertIdx2:
                    continue
                if (not (linkMatrixTmp.at[vertIdx2, vertIdx] == 0)) and linkMatrix.iat[vertIdx2, vertIdx2] > 0:
                    verticesMatrix.at[vertIdx, "order"] = 1

    loopcnt = 0
    # 0 -> ground vertices
    # 1 -> vertices connected to ground vetices
    # 2 -> others
    verticesMatrix["calculated"] = 0
    dataNp = np.zeros((len(t), 2, vertNum))
    calcOrder = 0
    while calcOrder < 3:
        for vertIdx in range(vertNum):
            if verticesMatrix.at[vertIdx, "order"] == calcOrder:
                if calcOrder == 0:

                    # ground vetices = original position
                    dataNp[:, :, vertIdx] = [verticesMatrix.at[vertIdx, "X"], verticesMatrix.at[vertIdx, "Y"]]
                    verticesMatrix.at[vertIdx, "calculated"] = 1

                elif calcOrder == 1:

                    # calculate with ground vertices
                    for vertIdx2 in range(vertNum):
                        if vertIdx == vertIdx2 or linkMatrix.at[vertIdx2, vertIdx2] <= 0:
                            continue
                        elif linkMatrixTmp.at[vertIdx, vertIdx2] == 1:
                            th0 = np.arctan2(verticesMatrix.at[vertIdx, "Y"] - verticesMatrix.at[vertIdx2, "Y"], verticesMatrix.at[vertIdx, "X"] - verticesMatrix.at[vertIdx2, "X"])
                            th = th0 + t * linkMatrix.at[vertIdx2, vertIdx2] * np.pi

                            L = np.sqrt((verticesMatrix.at[vertIdx, "X"] - verticesMatrix.at[vertIdx2, "X"])**2 + (verticesMatrix.at[vertIdx, "Y"] - verticesMatrix.at[vertIdx2, "Y"])**2)

                            dataNp[:, 0, vertIdx] = verticesMatrix.at[vertIdx2, "X"] + L * np.cos(th)
                            dataNp[:, 1, vertIdx] = verticesMatrix.at[vertIdx2, "Y"] + L * np.sin(th)

                    verticesMatrix.at[vertIdx, "calculated"] = 1

                else:

                    # count connected vertices
                    conVertices = []
                    for vertIdx2 in range(vertNum):
                        if linkMatrixTmp.at[vertIdx, vertIdx2] == 1 and verticesMatrix.at[vertIdx2, "calculated"] == 1:
                            conVertices.append(vertIdx2)

                    # connected with 2 calculated vertices
                    if len(conVertices) == 2:
                        L1 = np.sqrt((verticesMatrix.at[vertIdx, "X"] - verticesMatrix.at[conVertices[0], "X"])**2 + (verticesMatrix.at[vertIdx, "Y"] - verticesMatrix.at[conVertices[0], "Y"])**2)
                        L2 = np.sqrt((verticesMatrix.at[vertIdx, "X"] - verticesMatrix.at[conVertices[1], "X"])**2 + (verticesMatrix.at[vertIdx, "Y"] - verticesMatrix.at[conVertices[1], "Y"])**2)

                        X1 = dataNp[:, :, conVertices[0]]
                        X2 = dataNp[:, :, conVertices[1]]

                        X = three_bar_link(X1, L1, X2, L2, verticesMatrix.loc[vertIdx, ["X", "Y"]].to_list())
                        dataNp[:, :, vertIdx] = X

                        verticesMatrix.at[vertIdx, "calculated"] = 1

        if np.sum(np.all([(verticesMatrix.loc[:,"order"] == calcOrder).to_list(), (verticesMatrix.loc[:,"calculated"] == 0).to_list()], axis=0)) == 0:
            calcOrder = calcOrder + 1

        loopcnt = loopcnt + 1
        if loopcnt > 10:
            return []

    return dataNp


def create_animation(filepath, fileName, dataNp, linkMatrix):

    # def gen():
    #     for tt in t:
    #         yield tt, datas[tt]

    # # animation
    # def animate(data):

    #     [tt, data_x] = data

    #     for key in links.keys():
    #         idxs = key.split('-')
    #         idx = [int(i) for i in idxs]

    #         links[key].set_data([data_x[idx[0]][0], data_x[idx[1]][0]], [data_x[idx[0]][1], data_x[idx[1]][1]])

    #     for key in mars.keys():
    #         mars[key].set_data(data_x[key][0], data_x[key][1])

    #     for i in disp_mars_idx:
    #         while len(locus_mar[i]) <= locus_len:
    #             locus_mar[i].append(data_x[i])
    #         if len(locus_mar[i]) > locus_len:
    #             locus_mar[i].pop(0)

    #     for i in disp_mars_idx:
    #         for j in range(locus_len-1):
    #             locus_mar_plot[i][j].set_data([locus_mar[i][j][0], locus_mar[i][j+1][0]], [locus_mar[i][j][1], locus_mar[i][j+1][1]])


    #     # print('%.2f' % (tt))
    #     plt.savefig(r'%s\%s\fig_%05d.png' % (filepath, filename, tt/dt))

    # axis limits calculation
    xrange = [np.min(dataNp[:, 0, :]), np.max(dataNp[:, 0, :])]
    yrange = [np.min(dataNp[:, 1, :]), np.max(dataNp[:, 1, :])]

    if (xrange[1] - xrange[0])*9/16 > yrange[1] - yrange[0]:
        xlimits = [xrange[0] - (xrange[1]-xrange[0])*0.05, xrange[1] + (xrange[1]-xrange[0])*0.05]
        ylimits = [np.average(yrange) - (xrange[1]-xrange[0])*1.1/2*9/16, np.average(yrange) + (xrange[1]-xrange[0])*1.1/2*9/16]
    else:
        ylimits = [yrange[0] - (yrange[1]-yrange[0])*0.05, yrange[1] + (yrange[1]-yrange[0])*0.05]
        xlimits = [np.average(xrange) - (yrange[1]-yrange[0])*1.1/2*16/9, np.average(xrange) + (yrange[1]-yrange[0])*1.1/2*16/9]

    # initialization of figure
    fig, ax = plt.subplots(figsize=(32,18))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    plt.gca().spines["left"].set_visible(False)
    plt.gca().spines["right"].set_visible(False)
    plt.gca().spines["top"].set_visible(False)
    plt.gca().spines["bottom"].set_visible(False)
    plt.tick_params(labelbottom=False, labelleft=False, labelright=False, labeltop=False, bottom=False, left=False, right=False, top=False)

    ax.set_xlim(xlimits)
    ax.set_ylim(ylimits)
    ax.set_aspect("equal")

    color_name = {2:'Blues', 8:'Reds'}

    # link
    linkNum = int(np.sum(np.triu(linkMatrix, k=1)))
    links = {}
    for ilink in range(linkNum):
        links[ilink], = ax.plot([], [], '-', linewidth=5, color = 'black', zorder = 1)

    # vert
    vertNum = dataNp.shape[2]
    vertKind = []
    for ivert in range(vertNum):
        if linkMatrix.at[ivert, ivert] > 0:
            vertKind.append(1) # motor
        elif linkMatrix.at[ivert, ivert] < 0:
            vertKind.append(2) # ground but no act
        else:
            vertKind.append(0) # normal

    vertCol = ["gray", "blue", "gray"]
    vert = {}
    for ivert in range(vertNum):
        vert[ivert], = ax.plot([], [], 'o', markersize=30, color=vertCol[vertKind[ivert]], zorder=100)

    # locus
    disp_mars_idx = [3]

    locus_len = int(1/dt)
    locus_mar_plot = {}
    locus_mar = {}
    for i in disp_mars_idx:
        cm = plt.get_cmap("Blues")
        locus_mar_plot[i] = {}
        for j in range(locus_len-1):
            locus_mar_plot[i][j], = ax.plot([], [], '-', linewidth=3, color=cm(j/locus_len*0.3), zorder=10)

        locus_mar[i] = []

    # time step loop
    for istep in range(dataNp.shape[0]):

        print(f"\rfigure creating ... {istep+1}/{dataNp.shape[0]}", end="")

        # link
        linkIdx = findIndex_matrix(linkMatrix, 1)
        for ilink, vertList in enumerate(linkIdx):
            links[ilink].set_data(dataNp[istep, 0, vertList], dataNp[istep, 1, vertList])

        # vert
        for ivert in range(vertNum):
            vert[ivert].set_data([dataNp[istep, 0, ivert]], [dataNp[istep, 1, ivert]])

        plt.savefig(fr"{filepath}\{filename}\fig_{istep:05}.png")



if __name__ == "__main__":

    filepath = r"..\res"
    filename = "links_2_motors_1"

    settingFilepath = r".\link_mechanism_setting.xlsx"
    settingFile = pd.read_excel(settingFilepath)

    verticesMatrix = settingFile.iloc[4:14, 1:3]
    verticesMatrix.reset_index(inplace=True, drop=True)
    verticesMatrix.columns = ["X", "Y"]
    verticesMatrix = verticesMatrix.dropna(how="all")
    linkMatrix = settingFile.iloc[24:34, 1:11]
    linkMatrix.reset_index(inplace=True, drop=True)
    linkMatrix.columns = linkMatrix.index

    # time settings
    t_span = [0.0, 5.0]
    dt = 1/30 # 30fps
    t = np.arange(t_span[0], t_span[1], dt)

    dataNp = calc_link_behavior(t, verticesMatrix, linkMatrix)

    if len(dataNp) == 0:
        print("** error - link mechanism cannot be solved **")
        sys.exit()

    if not os.path.exists(rf"{filepath}\{filename}"):
        os.mkdir(rf"{filepath}\{filename}")

    # create figures
    create_animation(filepath, filename, dataNp, linkMatrix)

    # create animation
    cmdStr = fr"ffmpeg -r {int(1/dt)} -i {filepath}\{filename}\fig_%05d.png -vcodec libx264 -pix_fmt yuv420p -r {int(1/dt)} {filepath}\{filename}\{filename}.avi"
    subprocess.run(cmdStr, shell=True)

    # delete figures
    figList = glob.glob(fr"{filepath}\{filename}\*.png")
    for fig in figList:
        os.remove(fig)

    # copy setting file
    shutil.copy(settingFilepath, fr"{filepath}\{filename}\link_mechanism_setting.xlsx")
